"""Import shim for the stdlib-only lab: puts the repo root on sys.path and
stubs `torch` (the engine imports it only for `information_state_tensor`,
which the lab never calls)."""

import importlib.util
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


def have_kahuna_rs() -> bool:
    """Whether the built kahuna_rs extension is installed, for skipping the
    Rust tests without it. Without the wheel, `unittest discover -s lab` may
    import the source directory lab/kahuna_rs/ as a namespace package, which
    has no origin. An installed extension that fails to load raises, so a
    broken wheel fails the tests instead of skipping them."""
    spec = importlib.util.find_spec("kahuna_rs")
    if spec is None or spec.origin is None:
        return False
    import kahuna_rs

    if not hasattr(kahuna_rs, "Searcher"):
        raise ImportError(f"kahuna_rs at {spec.origin} has no Searcher")
    return True
