"""Check the guides shipped next to the Scalerina launcher."""
from pathlib import Path
import sys

folder = Path(sys.argv[1])
source = Path(__file__).resolve().parents[1] / 'docs' / 'portable'
expected = {'README_DE.md', 'README_EN.md'}
found = {p.name for p in folder.iterdir() if p.name.lower().startswith(('readme', 'liesmich'))}
if found != expected:
    raise ValueError(f'Unexpected portable guides: {sorted(found)}')
for name in expected:
    if (folder / name).read_text(encoding='utf-8') != (source / name).read_text(encoding='utf-8'):
        raise ValueError(f'Packaged guide differs from the source: {name}')
