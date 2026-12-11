"""Import shim for the stdlib-only lab: puts the repo root on sys.path and
stubs `torch` (the engine imports it only for `information_state_tensor`,
which the lab never calls)."""

import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import torch  # noqa: F401
except ImportError:
    sys.modules["torch"] = types.SimpleNamespace(Tensor=object, float32=None)
