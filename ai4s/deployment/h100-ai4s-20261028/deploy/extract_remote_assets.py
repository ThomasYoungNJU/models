from pathlib import Path,PurePosixPath
import hashlib,json,tarfile,time
A=Path('/public-mixed/yanglei/Ai4s');D=A/'deploy';start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
expected=json.loads((D/'asset_archive_expected.json').read_text());manifest=json.loads((D/'asset_manifest.json').read_text());lookup={x['relative']:x for x in manifest['files']}
partial=A/'sources/fengwu-assets-qualified-20261028.tar.gz.part';archive=partial.with_suffix('')
assert not archive.exists() and partial.stat().st_size==expected['bytes'] and sha(partial)==expected['sha256']
link=Path('/tmp/yanglei_h100_asset_archive_20261028_v1.tar.gz.part');assert link.is_symlink() and link.resolve()==partial;link.unlink();partial.replace(archive)
records=[]
with tarfile.open(archive,'r|gz') as tar:
 for item in tar:
  rel=PurePosixPath(item.name);assert item.isfile() and not rel.is_absolute() and '..' not in rel.parts
  assert item.name in lookup and item.size==lookup[item.name]['size']
  target=A/'assets'/rel;assert target.resolve().is_relative_to((A/'assets').resolve());target.parent.mkdir(parents=True,exist_ok=True)
  assert not target.exists();temporary=target.with_name(target.name+'.part');h=hashlib.sha256()
  with tar.extractfile(item) as source,temporary.open('xb') as out:
   while b:=source.read(8*1024*1024):h.update(b);out.write(b)
  assert h.hexdigest()==lookup[item.name]['sha256'],item.name
  temporary.replace(target);records.append(item.name)
  if len(records)%50==0:print(json.dumps(dict(verified=len(records),elapsed_s=time.monotonic()-start)),flush=True)
assert len(records)==len(set(records))==556 and set(records)==set(lookup)
link=A/'fengwu/FengWu_train/fengwu_era5';assert not link.exists() and not link.is_symlink();link.symlink_to(A/'assets/era5')
r=dict(state='complete',verified_files=556,verified_bytes=sum(x['size'] for x in lookup.values()),all_full_SHA256_verified=True,source_manifest_sha256=sha(D/'asset_manifest.json'),archive_sha256=expected['sha256'],archive_bytes=archive.stat().st_size,elapsed_s=time.monotonic()-start)
(D/'asset_validation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
