"""Active Java 1.16.1 simulation and visualization package.

Ensures both ``python -m Code`` from the repository root and direct script
execution from inside ``Code/`` resolve ``core.*`` imports consistently.
"""

from pathlib import Path
import sys

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
