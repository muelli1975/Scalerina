"""Check the exact previous release and prepare checksums for its replacement assets."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os

version = sys.argv[1]
folder = Path(sys.argv[2])
repo = os.environ['GITHUB_REPOSITORY']
release = json.loads(subprocess.check_output(['gh', 'api', f'repos/{repo}/releases/tags/v{version}']))
baseline = json.loads((Path(__file__).with_name('approved-assets.json')).read_text())[version]
actual = {item['name']: item['digest'].removeprefix('sha256:') for item in release['assets']}
assert actual == baseline and not release['draft'] and not release['immutable']
names = {name for name in baseline if name.startswith(repo.split('/')[-1] + '_') and name.endswith(('.zip', '.tar.gz'))}
assert {p.name for p in folder.iterdir() if p.is_file()} == names
for name in names:
    with (folder / name).open('rb') as f:
        actual[name] = hashlib.file_digest(f, 'sha256').hexdigest()
# Preserve the original checksum manifest's layout and its set of covered files.
subprocess.run(['gh','release','download','v'+version,'--repo',repo,'-p','SHA256SUMS.txt','-D',str(folder)],check=True)
checksum = folder/'SHA256SUMS.txt'
raw = checksum.read_bytes()
assert hashlib.sha256(raw).hexdigest() == baseline[checksum.name]
lines = []
seen = set()
for line in raw.splitlines(keepends=True):
    fields = line.strip().split(maxsplit=1)
    if len(fields) == 2:
        key = fields[1].decode().lstrip('*')
        if key in names:
            assert fields[0].decode() == baseline[key]
            line = line.replace(fields[0], actual[key].encode(), 1)
            seen.add(key)
    lines.append(line)
for missing in sorted(names - seen):
    lines.append(f'{actual[missing]}  {missing}\n'.encode())
checksum.write_bytes(b''.join(lines))
plan = dict(id=release['id'],assets={name:'sha256:'+value for name,value in baseline.items()},
            replace=sorted(names|{checksum.name}))
Path('release-plan.json').write_text(json.dumps(plan))
subprocess.run([sys.executable,str(Path(__file__).with_name('publish_assets.py')),'v'+version,
                'release-plan.json',str(folder)],check=True)
