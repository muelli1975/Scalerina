"""Check both portable guides and the program license in the extracted build."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from portable_layout import verify

verify(Path(sys.argv[1]))
