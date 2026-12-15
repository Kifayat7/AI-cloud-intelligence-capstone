"""Keeps at most one heavy model in memory (free cloud hosting has little RAM)."""
import gc
from typing import Callable

from config.settings import LOW_MEMORY_MODE

_loaded: dict[str, object] = {}


def load_exclusive(name: str, loader: Callable[[], object]):
    """Return the model called `name`, loading it with `loader()` if needed.

    In low-memory mode, loading a different model first releases the previous one.
    """
    if name in _loaded:
        return _loaded[name]
    if LOW_MEMORY_MODE:
        _loaded.clear()
        gc.collect()
    model = loader()
    _loaded[name] = model
    return model


def unload_all() -> None:
    _loaded.clear()
    gc.collect()
