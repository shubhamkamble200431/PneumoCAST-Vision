"""Create/install the exact checkpoint release; SHA-256 verified, no pickle execution."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen, Request
from urllib.error import URLError
from zipfile import ZipFile, ZIP_STORED, BadZipFile

ROOT = Path(__file__).resolve().parent
ASSET = 'pneumovision-weights-v1.0.0.zip'
TAG = 'v1.0.0'
MANIFEST = json.loads((ROOT / 'selected_models.json').read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, item):
    if not path.is_file() or sha256(path) != item['sha256']:
        raise ValueError(f'Missing or mismatched checkpoint: {path}')


def build(source, output):
    # Source is the root of the original working installation.
    for item in MANIFEST:
        verify(source / item['destination'], item)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + '.partial')
    try:
        with ZipFile(temp, 'w', compression=ZIP_STORED) as z:
            for item in MANIFEST:
                z.write(source / item['destination'], item['filename'])
                print('Packed:', item['filename'], flush=True)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Release asset: {output} ({output.stat().st_size / 1e6:.1f} MB)')


def install(archive, replace=False):
    # Read only explicitly named members; never extract arbitrary archive paths.
    with ZipFile(archive) as z:
        names = z.namelist()
        for item in MANIFEST:
            if names.count(item['filename']) != 1:
                raise ValueError(f'Expected exactly one archive member: {item["filename"]}')
        for item in MANIFEST:
            dest = ROOT / item['destination']
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + '.importing')
            try:
                if dest.is_file() and sha256(dest) == item['sha256']:
                    print('Already verified:', item['name'], flush=True)
                else:
                    if dest.exists() and not replace:
                        raise ValueError(f'Existing checkpoint differs: {dest}. Back up and use --replace.')
                    with z.open(item['filename']) as src, temp.open('wb') as out:
                        shutil.copyfileobj(src, out, length=1024*1024)
                    verify(temp, item)
                    temp.replace(dest)
                    print('Installed and verified:', item['name'], flush=True)
                if 'metadata' in item:
                    target = ROOT / item['metadata_destination']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / item['metadata'], target)
            finally:
                temp.unlink(missing_ok=True)
    print('9/9 checkpoints verified. Next: python verify_models.py --model all')


def repository(repo):
    if not repo:
        try:
            repo = subprocess.check_output(['git','remote','get-url','origin'], cwd=ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            raise ValueError('No GitHub origin found. Pass --repo OWNER/REPO.') from None
    repo = re.sub(r'^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)', '', repo).removesuffix('.git').rstrip('/')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise ValueError('Expected a GitHub repository in OWNER/REPO form.')
    return repo


def download(repo, replace):
    url = f'https://github.com/{repository(repo)}/releases/download/{TAG}/{ASSET}'
    print('Downloading:', url, flush=True)
    with tempfile.TemporaryDirectory(prefix='pneumovision-weights-') as tmp:
        archive = Path(tmp) / ASSET
        with urlopen(Request(url, headers={'User-Agent':'PneumoVision/1.0'}), timeout=120) as src, archive.open('wb') as out:
            size = 0
            next_report = 100_000_000
            while chunk := src.read(1024*1024):
                size += len(chunk)
                if size > 2_000_000_000:
                    raise ValueError('Unexpected release size (over 2 GB).')
                out.write(chunk)
                if size >= next_report:
                    print(f'Downloaded {size/1e6:.0f} MB', flush=True)
                    next_report += 100_000_000
        install(archive, replace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build'); b.add_argument('--source', type=Path, default=ROOT); b.add_argument('--output', type=Path, default=ROOT/ASSET)
    i = sub.add_parser('install'); i.add_argument('archive', type=Path); i.add_argument('--replace', action='store_true')
    d = sub.add_parser('download'); d.add_argument('--repo'); d.add_argument('--replace', action='store_true')
    a = p.parse_args()
    try:
        if a.command == 'build': build(a.source.resolve(), a.output.resolve())
        elif a.command == 'install': install(a.archive.resolve(), a.replace)
        else: download(a.repo, a.replace)
    except (OSError, ValueError, BadZipFile, URLError) as e:
        print(f'Error: {e}', file=sys.stderr)
        if a.command == 'download': print('Check that the public v1.0.0 release and exact asset exist. Or download the asset manually and use the install command.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
