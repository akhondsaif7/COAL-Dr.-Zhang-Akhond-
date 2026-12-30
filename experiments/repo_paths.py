"""
Where things live, for every script in this folder.

Importing this puts coal/ on the import path, so it must come before any coal_*
import. result(name) is the full path of a file in results/. Both are derived
from this file's own location, so the scripts run from any working directory.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

_CORE = os.path.join(ROOT, 'coal')
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)


def result(name):
    """Full path of results/<name>."""
    return os.path.join(RESULTS, name)
