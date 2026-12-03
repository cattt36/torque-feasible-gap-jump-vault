"""Import helpers from stage1_reference/build_reference.py without its quadprog dependency
(not installed in the L40 venv; the new builder solves the contact QP with scipy NNLS)."""
import os
import sys
import types

if "quadprog" not in sys.modules:
    try:
        import quadprog  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["quadprog"] = types.ModuleType("quadprog")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage1_reference"))
import build_reference as s1  # noqa: E402
