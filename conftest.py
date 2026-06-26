"""pytest configuration — ensures the project root is on sys.path."""

import sys
from pathlib import Path

_proj_root = Path(__file__).resolve().parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))
