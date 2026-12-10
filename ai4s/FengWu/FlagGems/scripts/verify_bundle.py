"""Verify the pinned multi-platform source bundle without importing vendor code."""
import argparse,hashlib,json,pathlib

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest_files(root):return {p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}

def verify(root):
 root=pathlib.Path(root).resolve();release=json.loads((root/'release.json').read_text('utf8'));assert release['bundle_version']=='1.0.10'
 expected={'release.json'};counts={}
 for name,component in release['components'].items():
  p=root/component['manifest'];assert sha(p)==component['manifest_sha256'],name
  files=json.loads(p.read_text('utf8'));base=root/component['root'];assert manifest_files(base)==files,('Component bytes or file set differ',name)
  counts[name]=len(files);expected.add(component['manifest']);expected.update((pathlib.PurePosixPath(component['root'])/x).as_posix() for x in files)
 for name,digest in release['control_files'].items():assert sha(root/name)==digest,name;expected.add(name)
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts};assert actual==expected,('Unexpected/missing bundle files',sorted(actual^expected)[:10])
 catalog=json.loads((root/'supplement/fengwu_gems/catalog.json').read_text('utf8'))
 for family,entry in catalog.items():
  base=root/'bases'/family/'src/flag_gems';lock=json.loads((root/'reproduction/fg'/family/'manifest.json').read_text('utf8'))
  assert manifest_files(base)==lock['qualified_source_sha256'],('Qualified complete base differs',family)
  selected={p.relative_to(base).as_posix():sha(p) for p in base.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.yaml','.yml','.cpp') and '__pycache__' not in p.parts}
  assert selected==entry['required_base_sources'],('Existing loader admission differs',family)
  for name,digest in entry['files'].items():assert sha(root/'supplement/fengwu_gems/backends'/family/name)==digest,(family,name)
 return dict(bundle_version=release['bundle_version'],verified_components=counts,platforms=list(catalog),full_vendor_bases_exact=True,supplement_catalog_exact=True,h100_FlagGems='off',files=len(actual))

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]);args=parser.parse_args();print(json.dumps(verify(args.root),ensure_ascii=False,indent=2))
