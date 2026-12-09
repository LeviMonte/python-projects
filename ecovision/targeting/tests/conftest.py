# MIT License -- see LICENSE file.
"""Make the package importable without installation (repo-root layout)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
