"""Root-level test configuration: make the original src/ package importable for
the legacy Phase 4 tests.  Script directories are added by each test package's
_helpers module."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))
