// Process-local MUPTI activity capture. Built against the installed SDK only.
// Concurrent kernels are required: serialized KERNEL profiling is not used.
#include <mupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <string>
#include <sstream>
#include <iomanip>
static std::mutex mutex_;
static FILE *output_=nullptr;
static size_t dropped_=0, errors_=0, records_=0;
static bool active_=false;
static std::string quoted(const char *s) {
  std::ostringstream o; o << '"';
  for (const unsigned char *p=(const unsigned char*)(s?s:"");*p;++p) {
    switch(*p) {case '\\':o<<"\\\\";break;case '"':o<<"\\\"";break;
      case '\n':o<<"\\n";break;case '\r':o<<"\\r";break;case '\t':o<<"\\t";break;
      default:if(*p<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<(int)*p<<std::dec;else o<<(char)*p;}
  } o << '"'; return o.str();
}
static void line(const std::string &s) {std::lock_guard<std::mutex> g(mutex_);if(output_)fprintf(output_,"%s\n",s.c_str());}
static void MUPTIAPI request(uint8_t **buffer,size_t *size,size_t *maxrecords) {
  *size=8*1024*1024;*maxrecords=0;*buffer=nullptr;
  if(posix_memalign((void**)buffer,64,*size)) {std::lock_guard<std::mutex>g(mutex_);++errors_;}
}
static void MUPTIAPI complete(MUcontext context,uint32_t stream,uint8_t *buffer,size_t,size_t valid) {
  MUpti_Activity *record=nullptr;
  for (;;) {
    MUptiResult code=muptiActivityGetNextRecord(buffer,valid,&record);
    if(code==MUPTI_ERROR_MAX_LIMIT_REACHED)break;
    if(code!=MUPTI_SUCCESS) {std::lock_guard<std::mutex>g(mutex_);++errors_;break;}
    uint64_t start=0,end=0,bytes=0;uint32_t dev=0,ctx=0,st=0,corr=0,copy=0;
    const char *name="UNMATCHED";int kind=(int)record->kind;
    if(record->kind==MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      auto *r=(MUpti_ActivityKernel6*)record;start=r->start;end=r->end;dev=r->deviceId;ctx=r->contextId;st=r->streamId;corr=r->correlationId;name=r->name;
    } else if(record->kind==MUPTI_ACTIVITY_KIND_MEMCPY) {
      auto *r=(MUpti_ActivityMemcpy4*)record;start=r->start;end=r->end;dev=r->deviceId;ctx=r->contextId;st=r->streamId;corr=r->correlationId;copy=r->copyKind;bytes=r->bytes;name="memcpy";
    } else if(record->kind==MUPTI_ACTIVITY_KIND_MEMSET) {
      auto *r=(MUpti_ActivityMemset3*)record;start=r->start;end=r->end;dev=r->deviceId;ctx=r->contextId;st=r->streamId;corr=r->correlationId;bytes=r->bytes;name="memset";
    } else if(record->kind==MUPTI_ACTIVITY_KIND_MEMCPY2) {
      auto *r=(MUpti_ActivityMemcpyPtoP3*)record;start=r->start;end=r->end;dev=r->deviceId;ctx=r->contextId;st=r->streamId;corr=r->correlationId;copy=r->copyKind;bytes=r->bytes;name="memcpyPtoP";
    }
    std::ostringstream o;o<<"{\"kind\":"<<kind<<",\"start_ns\":"<<start<<",\"end_ns\":"<<end
      <<",\"device\":"<<dev<<",\"context\":"<<ctx<<",\"stream\":"<<st<<",\"correlation\":"<<corr
      <<",\"copy_kind\":"<<copy<<",\"bytes\":"<<bytes<<",\"name\":"<<quoted(name)<<"}";
    line(o.str()); {std::lock_guard<std::mutex>g(mutex_);++records_;}
  }
  size_t dropped=0;auto code=muptiActivityGetNumDroppedRecords(context,stream,&dropped);
  {std::lock_guard<std::mutex>g(mutex_);dropped_+=dropped;if(code!=MUPTI_SUCCESS)++errors_;}
  free(buffer);
}
extern "C" int trace_start(const char *path) {
  if(active_||output_)return -1;
  output_=fopen(path,"wx");if(!output_)return -2;
  auto code=muptiActivityRegisterCallbacks(request,complete);if(code!=MUPTI_SUCCESS)return (int)code;
  for(auto kind:{MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,MUPTI_ACTIVITY_KIND_MEMCPY,MUPTI_ACTIVITY_KIND_MEMSET,MUPTI_ACTIVITY_KIND_MEMCPY2}) {
    code=muptiActivityEnable(kind);if(code!=MUPTI_SUCCESS)return (int)code;
  } active_=true;return 0;
}
extern "C" int trace_mark(const char *label) {
  uint64_t t=0;auto c=muptiGetTimestamp(&t);if(c!=MUPTI_SUCCESS)return (int)c;
  line("{\"marker\":"+quoted(label)+",\"timestamp_ns\":"+std::to_string(t)+"}");return 0;
}
extern "C" int trace_stop() {
  if(!active_)return -1;
  int failed=0;
  for(auto kind:{MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,MUPTI_ACTIVITY_KIND_MEMCPY,MUPTI_ACTIVITY_KIND_MEMSET,MUPTI_ACTIVITY_KIND_MEMCPY2}) {
    auto c=muptiActivityDisable(kind);if(c!=MUPTI_SUCCESS)failed=(int)c;
  }
  auto code=muptiActivityFlushAll(0);if(code!=MUPTI_SUCCESS)failed=(int)code;
  line("{\"summary\":true,\"records\":"+std::to_string(records_)+",\"dropped\":"+std::to_string(dropped_)+",\"errors\":"+std::to_string(errors_)+"}");
  {std::lock_guard<std::mutex>g(mutex_);fflush(output_);fclose(output_);output_=nullptr;active_=false;}
  if(errors_||dropped_)return -3;return failed;
}
// Capability test only: force the driver memcpy/memset paths, since Torch may
// validly implement copy_/zero_ as kernels. Never called by the model workload.
extern "C" int probe_copy_memset(void *dst,const void *src,size_t bytes) {
  auto c=muMemcpyDtoD((MUdeviceptr)(uintptr_t)dst,(MUdeviceptr)(uintptr_t)src,bytes);
  if(c!=MUSA_SUCCESS)return (int)c;
  return (int)muMemsetD8((MUdeviceptr)(uintptr_t)dst,0,bytes);
}
