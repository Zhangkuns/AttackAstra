"""Stage only inference files in the private T4 dataset, using the local hf environment."""

import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

REPO = 'Barbin/attackastra-t4-probe'


def stage(weights, simulator, epoch):
    from huggingface_hub import CommitOperationAdd, HfApi, get_hf_file_metadata, hf_hub_url

    api = HfApi(endpoint='https://huggingface.co', token=True)
    info = api.dataset_info(REPO)
    if info.private is not True or info.id != REPO:
        raise ValueError('expected private evaluation dataset')
    files = {}
    operations = []
    for path in (weights, simulator):
        with path.open('rb') as src:
            sha = hashlib.file_digest(src, 'sha256').hexdigest()
        prefix = f'epoch-{epoch:06d}' if path == weights else 'simulator'
        key = f'student-t4/{prefix}/{sha}/{path.name}'
        files[path.name] = dict(path=key, sha256=sha, size=path.stat().st_size)
        operations.append(CommitOperationAdd(path_in_repo=key, path_or_fileobj=path))
    revision = api.create_commit(repo_id=REPO, repo_type='dataset', operations=operations,
                                 commit_message=f'Stage T4 student inference epoch {epoch}').oid
    links = {}
    for name, entry in files.items():
        url = hf_hub_url(REPO, entry['path'], repo_type='dataset', revision=revision, endpoint=api.endpoint)
        meta = get_hf_file_metadata(url, token=True, timeout=30)
        target = urlsplit(meta.location)
        if (meta.commit_hash != revision or meta.etag != entry['sha256'] or meta.size != entry['size']
                or target.scheme != 'https' or not target.query
                or not (target.hostname or '').endswith(('.hf.co', '.huggingface.co'))):
            raise ValueError('expected verified, signed HF download')
        links[name] = meta.location
    # The parent owns a mode-0700 temporary directory. Never emit the links to stdout.
    (weights.parent / 'links.json').write_text(json.dumps(links))
    return dict(repo=REPO, revision=revision, files=files)


if __name__ == '__main__':
    try:
        print(json.dumps(stage(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))))
    except Exception as exc:
        # Hub errors can contain signed URLs.
        print(type(exc).__name__)
        sys.exit(1)
