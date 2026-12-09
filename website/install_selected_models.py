"""Install the exact nine selected checkpoints, with matched supplied metadata.
No interactive model mapping, no training, no unsafe pickle loading.
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
from zipfile import ZipFile
ROOT = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def install(source, replace=False):
    if not source.is_dir(): raise SystemExit(f'Folder not found: {source}')
    manifest=json.loads((ROOT/'selected_models.json').read_text())
    names={m['filename'] for m in manifest}|{m['bundle'] for m in manifest if 'bundle' in m}
    files={n:[] for n in names}
    for path in source.rglob('*'):
        if path.is_file() and path.name in files: files[path.name].append(path)
    errors=[]
    for m in manifest:
        dest=ROOT/m['destination']; dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.name+'.importing')
        try:
            if dest.is_file() and digest(dest)==m['sha256']:
                print('Already installed:',m['name'],flush=True)
            else:
                if dest.exists() and not replace: raise ValueError(f'Existing file differs: {dest}. Back it up or rerun with --replace.')
                candidates=files[m['filename']]
                hit=next((p for p in candidates if digest(p)==m['sha256']),None)
                if hit:
                    shutil.copyfile(hit,tmp)
                elif 'bundle' in m:
                    for bundle in files[m['bundle']]:
                        with ZipFile(bundle) as z:
                            if m['member'] in z.namelist():
                                with z.open(m['member']) as r,tmp.open('wb') as w:shutil.copyfileobj(r,w)
                                if digest(tmp)==m['sha256']: break
                    else: raise FileNotFoundError(f'Need {m["filename"]} or {m["bundle"]}')
                else: raise FileNotFoundError(f'Need exact supplied file {m["filename"]} in {source} (including subfolders)')
                if digest(tmp)!=m['sha256']: raise ValueError('Checksum mismatch')
                tmp.replace(dest)
                print('Installed:',m['name'],flush=True)
            if 'metadata' in m:
                md=ROOT/m['metadata_destination']; md.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/m['metadata'],md)
                print('  Matched tuned settings installed',flush=True)
        except (OSError, ValueError, KeyError) as e:
            errors.append(m['name']);print('FAILED:',m['name'],str(e),flush=True)
        finally: tmp.unlink(missing_ok=True)
    print(f'\n{len(manifest)-len(errors)}/{len(manifest)} selected checkpoints installed and SHA-256 verified.')
    if errors: print('Missing or failed:',', '.join(errors));return 1
    print('Next: run verify_models.py --model all. File verification is not inference verification.');return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path.home()/'Downloads');p.add_argument('--replace',action='store_true',help='Replace a mismatched existing checkpoint after backing it up');a=p.parse_args();sys.exit(install(a.source.resolve(),a.replace))
