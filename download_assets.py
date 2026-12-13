"""Download project data and models next to the notebook."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def download_archive(asset, base_url):
    expected = asset['members']
    if all((ROOT / member['path']).is_file()
           and sha256(ROOT / member['path']) == member['sha256'] for member in expected):
        print(asset['name'] + ': already present', flush=True)
        return
    cache = ROOT / '.downloads'
    cache.mkdir(exist_ok=True)
    archive = cache / asset['name']
    if not archive.exists() or sha256(archive) != asset['sha256']:
        temporary = archive.with_suffix('.partial')
        url = base_url + '/' + asset['name']
        print('Downloading ' + url, flush=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'nlp-slop-detector'})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output, length=8 * 1024**2)
        if sha256(temporary) != asset['sha256']:
            raise RuntimeError('SHA-256 mismatch: ' + asset['name'])
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as source:
        if set(source.namelist()) != {member['path'] for member in expected}:
            raise RuntimeError('Unexpected archive contents: ' + asset['name'])
        for member in expected:
            destination = (ROOT / member['path']).resolve()
            if ROOT not in destination.parents:
                raise RuntimeError('Unsafe archive path')
        source.extractall(ROOT)
    for member in expected:
        if sha256(ROOT / member['path']) != member['sha256']:
            raise RuntimeError('File checksum mismatch: ' + member['path'])
    archive.unlink()
    print(asset['name'] + ': verified and extracted', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-only', action='store_true', help='Download only data for the report notebook')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'assets.json').read_text())
    url = f'https://github.com/{manifest["repository"]}/releases/download/{manifest["release"]}'
    for asset in manifest['assets']:
        if not args.data_only or asset['name'] == 'dataset.zip':
            download_archive(asset, url)
    if not args.data_only:
        from huggingface_hub import snapshot_download

        for model in manifest['qwen']:
            print('Downloading ' + model['repo'] + ' at ' + model['revision'], flush=True)
            snapshot_download(model['repo'], revision=model['revision'],
                              local_dir=ROOT / 'models' / model['directory'],
                              allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'])
        print('Models ready; predict.py can run offline', flush=True)
    else:
        print('Data ready; the notebook can read data/ and results/', flush=True)


if __name__ == '__main__':
    main()
