"""Verify the exact processed benchmark bytes, without ML dependencies."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf-8'))
errors = []
for dataset, info in manifest['datasets'].items():
    for entry in info['files']:
        path = root / entry['path']
        if not path.is_file():
            errors.append('Missing: ' + entry['path'])
            continue
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        if path.stat().st_size != entry['bytes'] or h.hexdigest() != entry['sha256']:
            errors.append('Mismatch: ' + entry['path'])
if errors:
    print('\n'.join(errors))
    sys.exit(1)
print('All processed benchmark files match the manifest.')
