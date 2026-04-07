from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


_SOURCE_PATH = Path(__file__).with_name("Speech analyzer.py")
_SPEC = spec_from_file_location("speech_analyzer_impl", _SOURCE_PATH)

if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load analyzer module from {_SOURCE_PATH}")

_MODULE = module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def __getattr__(name):
    return getattr(_MODULE, name)


__all__ = [name for name in dir(_MODULE) if not name.startswith("_")]
