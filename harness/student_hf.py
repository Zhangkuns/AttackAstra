"""Stage only inference files in the private T4 dataset, using the local hf environment."""

import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

REPO = 'Barbin/attackastra-t4-probe'
PART = 32 * 2**20


def retryable(exc):
    seen = set()
    transient = False
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        if status is not None:
            return status in (408, 429) or status >= 500
        transient |= (isinstance(exc, (RuntimeError, ConnectionError, TimeoutError))
                      or type(exc).__module__.startswith(('httpx', 'httpcore')))
        exc = exc.__cause__ or exc.__context__
    return transient


def stage(weights, simulator, epoch, *, split=False):
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(endpoint='https://huggingface.co', token=True)
    info = api.dataset_info(REPO, files_metadata=True)
    if info.private is not True or info.id != REPO:
        raise ValueError('expected private evaluation dataset')
    files = {}
    known = {item.rfilename: item.lfs.sha256 for item in info.siblings if item.lfs}
    revision = info.sha

    def ensure(key, sha, source):
        nonlocal revision
        if key in known:
            if known[key] != sha:
                raise ValueError('existing HF content mismatch')
            return
        op = CommitOperationAdd(path_in_repo=key, path_or_fileobj=source)
        revision = api.create_commit(repo_id=REPO, repo_type='dataset', operations=[op],
                                     commit_message=f'Stage T4 student inference epoch {epoch}').oid

    for path in (weights, simulator):
        with path.open('rb') as src:
            sha = hashlib.file_digest(src, 'sha256').hexdigest()
        prefix = f'epoch-{epoch:06d}' if path == weights else 'simulator'
        key = f'student-t4/{prefix}/{sha}/{path.name}'
        files[path.name] = dict(path=key, sha256=sha, size=path.stat().st_size)
        if split and path == weights and key not in known:
            parts = files[path.name]['parts'] = []
            with path.open('rb') as src:
                while chunk := src.read(PART):
                    part = dict(path=f'{key}.part-{len(parts):04d}.bin', size=len(chunk),
                                sha256=hashlib.sha256(chunk).hexdigest())
                    ensure(part['path'], part['sha256'], chunk)
                    parts.append(part)
        else:
            ensure(key, sha, path)
    manifest = dict(repo=REPO, revision=revision, files=files)
    if not split:
        sign(weights.parent, manifest)
    return manifest


def sign(folder, manifest):
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

    api = HfApi(endpoint='https://huggingface.co', token=True)
    if manifest['repo'] != REPO or api.dataset_info(REPO).private is not True:
        raise ValueError('expected private evaluation dataset')
    revision = manifest['revision']

    def signed(entry):
        if not entry['path'].startswith('student-t4/') or '..' in entry['path']:
            raise ValueError('invalid input path')
        url = hf_hub_url(REPO, entry['path'], repo_type='dataset', revision=revision, endpoint=api.endpoint)
        meta = get_hf_file_metadata(url, token=True, timeout=30)
        target = urlsplit(meta.location)
        if (meta.commit_hash != revision or meta.etag != entry['sha256'] or meta.size != entry['size']
                or target.scheme != 'https' or not target.query
                or not (target.hostname or '').endswith(('.hf.co', '.huggingface.co'))):
            raise ValueError('expected verified, signed HF download')
        return meta.location

    links = {}
    for name, entry in manifest['files'].items():
        links[name] = [signed(p) for p in entry['parts']] if 'parts' in entry else signed(entry)
    # The parent owns a mode-0700 temporary directory. Never emit the links to stdout.
    (folder / 'links.json').write_text(json.dumps(links))


if __name__ == '__main__':
    try:
        if sys.argv[1] == '--sign':
            path = Path(sys.argv[2])
            sign(path.parent, json.loads(path.read_text()))
        else:
            print(json.dumps(stage(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]),
                                   split=sys.argv[4:] == ['--split'])))
    except Exception as exc:
        # Hub errors can contain signed URLs.
        print(type(exc).__name__)
        sys.exit(75 if retryable(exc) else 1)
