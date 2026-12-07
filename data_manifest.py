"""One content-hash pass, followed by metadata-validated reuse within this run."""
import hashlib
import json
from pathlib import Path


def metadata_signature(dataset):
    digest = hashlib.sha256()
    for identifier in dataset.ids:
        for side in ('exterior', 'interior'):
            path = dataset.image_dir / f'{identifier}_{side}.png'
            stat = path.stat()
            digest.update(json.dumps([path.name, stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns]).encode())
            digest.update(b'\n')
    return digest.hexdigest()


def content_signature(dataset):
    digest = hashlib.sha256()
    for index, identifier in enumerate(dataset.ids):
        for side in ('exterior', 'interior'):
            path = dataset.image_dir / f'{identifier}_{side}.png'
            file_digest = hashlib.sha256()
            with path.open('rb') as file:
                for chunk in iter(lambda: file.read(4*1024*1024), b''):
                    file_digest.update(chunk)
            digest.update(json.dumps([path.name, file_digest.hexdigest()]).encode())
            digest.update(b'\n')
        if (index+1) % 1000 == 0:
            print(f'Input integrity: {index+1}/{len(dataset.ids)} sherds hashed', flush=True)
    return digest.hexdigest()


def verified_cached_signature(dataset, path):
    saved = json.loads(Path(path).read_text())
    if saved['ids'] != dataset.ids or saved['metadata_sha256'] != metadata_signature(dataset):
        raise ValueError('Input collection changed since preflight; rebuild manifest before training')
    return saved['content_sha256']


def prepare(dataset, path):
    path = Path(path)
    if path.exists():
        verified_cached_signature(dataset, path)
        print('Reused verified input manifest', flush=True)
        return
    before = metadata_signature(dataset)
    content = content_signature(dataset)
    if before != metadata_signature(dataset):
        raise ValueError('Input files changed during hashing')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(ids=dataset.ids, metadata_sha256=before,
        content_sha256=content, excluded_unpaired=dataset.excluded_unpaired), indent=2))
    tmp.replace(path)
