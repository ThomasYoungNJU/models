// Private comparison shim into the installed vendor Torch native kernels.
// These GEMMs/BMMs are NATIVE, never counted as FlagGems coverage.
#include <torch/extension.h>
#include <ATen/ops/addmm_native.h>
#include <ATen/ops/bmm_native.h>
template <class Base> struct GivenOutput : public Base {
 at::Tensor out;
 explicit GivenOutput(at::Tensor v):out(std::move(v)){}
 const at::Tensor& maybe_get_output(int64_t index) override {
  TORCH_CHECK(index==0,"one output only");return out;
 }
 void set_output_raw_strided(int64_t index,at::IntArrayRef sizes,
  at::IntArrayRef strides,at::TensorOptions options,at::DimnameList names={}) override {
  TORCH_CHECK(index==0 && out.sizes()==sizes,"native meta output shape mismatch");
 }
 void set_output_strided(int64_t index,at::IntArrayRef sizes,
  at::IntArrayRef strides,at::TensorOptions options,at::DimnameList names={}) override {
  set_output_raw_strided(index,sizes,strides,options,names);
 }
};
at::Tensor addmm(const at::Tensor& bias,const at::Tensor& a,const at::Tensor& b) {
 TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(),"device only");
 TORCH_CHECK(a.scalar_type()==at::kFloat && b.scalar_type()==at::kFloat && bias.scalar_type()==at::kFloat,"FP32 only");
 TORCH_CHECK(a.dim()==2 && b.dim()==2 && a.size(1)==b.size(0),"matrix shape");
 auto out=at::empty({a.size(0),b.size(1)},a.options());
 GivenOutput<at::native::structured_addmm_out_cuda> op(out);
 op.meta(bias,a,b,1,1);op.impl(bias,a,b,1,1,out);return out;
}
at::Tensor bmm(const at::Tensor& a,const at::Tensor& b) {
 TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.scalar_type()==at::kFloat && b.scalar_type()==at::kFloat,"FP32 device only");
 TORCH_CHECK(a.dim()==3 && b.dim()==3 && a.size(0)==b.size(0) && a.size(2)==b.size(1),"batch matrix shape");
 auto out=at::empty({a.size(0),a.size(1),b.size(2)},a.options());
 GivenOutput<at::native::structured_bmm_out_cuda> op(out);
 op.meta(a,b);op.impl(a,b,out);return out;
}
at::Tensor bmm_out(const at::Tensor& a,const at::Tensor& b,at::Tensor out) {
 TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.scalar_type()==at::kFloat && b.scalar_type()==at::kFloat && out.scalar_type()==at::kFloat,"FP32 device only");
 TORCH_CHECK(a.dim()==3 && b.dim()==3 && a.size(0)==b.size(0) && a.size(2)==b.size(1),"batch matrix shape");
 GivenOutput<at::native::structured_bmm_out_cuda> op(out);op.meta(a,b);op.impl(a,b,out);return out;
}
at::Tensor addmm_out(const at::Tensor& bias,const at::Tensor& a,const at::Tensor& b,at::Tensor out) {
 TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda() && out.is_cuda(),"device only");
 TORCH_CHECK(a.scalar_type()==at::kFloat && b.scalar_type()==at::kFloat && bias.scalar_type()==at::kFloat && out.scalar_type()==at::kFloat,"FP32 only");
 GivenOutput<at::native::structured_addmm_out_cuda> op(out);op.meta(bias,a,b,1,1);op.impl(bias,a,b,1,1,out);return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("addmm",&addmm);m.def("bmm",&bmm);m.def("bmm_out",&bmm_out);m.def("addmm_out",&addmm_out);}
