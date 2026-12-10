"""Reconstruct an exact qualified FG source tree from an untouched original."""
import hashlib,json,pathlib,shutil,tarfile,zipfile

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe_file(root,name,data):
 rel=pathlib.PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts
 p=root/pathlib.Path(name);assert p.resolve().is_relative_to(root.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)

def rebuild(ai4s,family):
 ai4s=pathlib.Path(ai4s);kit=ai4s/'deploy';meta=json.loads((kit/'fg'/family/'manifest.json').read_text())
 archive=ai4s/'sources'/('original.whl' if meta['original_archive_format']=='wheel' else 'original.tar.gz')
 assert sha(archive)==meta['original_archive_sha256']
 pristine=ai4s/'sources/FlagGems-pristine';active=ai4s/'FlagGems'
 assert not pristine.exists() and not active.exists(),'Existing source tree: inspect receipt, never overwrite'
 pristine.mkdir();active.mkdir()
 if meta['original_archive_format']=='wheel':
  with zipfile.ZipFile(archive) as z:
   for name in z.namelist():
    if name.startswith('flag_gems/') and not name.endswith('/'):safe_file(pristine,'src/'+name,z.read(name))
 else:
  with tarfile.open(archive,'r:gz') as t:
   for item in t.getmembers():
    if item.isfile():safe_file(pristine,item.name,t.extractfile(item).read())
 package=pristine/'src/flag_gems'
 clean={p.relative_to(package).as_posix():sha(p) for p in package.rglob('*') if p.is_file()}
 assert clean==meta['pristine_package_sha256'],'Original source bytes differ'
 assert not any(n.startswith('fengwu_') or '/fengwu_' in n for n in clean)
 # Preserve a separate untouched extraction before applying any changes.
 for p in pristine.rglob('*'):
  if p.is_file():safe_file(active,p.relative_to(pristine).as_posix(),p.read_bytes())
 target=active/'src/flag_gems'
 for name in meta['removed_pristine_files']:
  p=target/name;assert p.resolve().is_relative_to(target.resolve()) and p.is_file();p.unlink()
 patchroot=kit/'fg'/family/'patches'
 for name,record in meta['modified_or_added_files'].items():
  p=patchroot/name;assert sha(p)==record['qualified_sha256'];safe_file(target,name,p.read_bytes())
 actual={p.relative_to(target).as_posix():sha(p) for p in target.rglob('*') if p.is_file()}
 assert actual==meta['qualified_source_sha256'],'Rebuilt FG differs from accepted base'
 proof=dict(family=family,original_source=meta['original_source'],original_archive_sha256=meta['original_archive_sha256'],pristine_files=len(clean),pristine_unmodified_verified=True,applied_files=len(meta['modified_or_added_files']),removed_files=meta['removed_pristine_files'],qualified_files=len(actual),qualified_full_source_exact=True,original_and_active_separate=True,source=str(target))
 (active/'FG_SOURCE_RECEIPT.json').write_text(json.dumps(proof,indent=2)+'\n')
 (kit/'flaggems_rebuild_receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
 return proof

if __name__=='__main__':
 import sys
 print(json.dumps(rebuild(sys.argv[1],sys.argv[2])))
