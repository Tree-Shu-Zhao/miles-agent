"""Hand FlashAttention 4 its own spelling of an unbounded attention window, at Transformer Engine's FA4 call sites.

Wired as miles' Megatron init hook (--custom-megatron-init-path, launcher.misc_args): every train actor runs it once
after Megatron's init, before the model is built.

Why. TE spells an unbounded window side -1 and passes its causal window (-1, 0) to FA4 together with causal=True.
FA4 spells an unbounded side None. Since flash-attn-4 4.0.0b30 (Dao-AILab/flash-attention#2490) FA4 clears a negative
window only when both sides are negative, so (-1, 0) resolves to a local window with left bound -1. That band is
[row + 1, row], so it is empty:

- the forward is wrong (all zeros on sm_120; wrong but nonzero on SM100);
- the SM100 head_dim=256 backward refuses local attention ("SM100 backward with head_dim=256 does not support local
  attention").

Qwen3.5's full-attention layers have head_dim 256: the first train step under the miles v0.2.0 image crashed
there (2026-12-04). Upstream: radixark/miles#4735 (issue), radixark/miles#4465 (the same wrapper inside miles, open),
TransformerEngine#3540 (TE's fix), radixark/TransformerEngine 6d8b505 (its backport).

The translation is exact. In TE a negative side always means "unbounded" (check_set_window_size). Non-negative sides
(real sliding windows) pass through unchanged, and other FA4 callers keep FA4's own semantics. On a TE that already
translates, the wrapper sees None sides and passes them on, and it never wraps twice. Without TE, or with a TE that has
no FA4 entry points, it does nothing. Drop it once every image the project runs ships a TE with the backport.
"""

import functools
import importlib
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

TE_BACKENDS_MODULE = "transformer_engine.pytorch.attention.dot_product_attention.backends"
# TE resolves these module globals at call time, so rebinding them reaches every FA4 call TE makes: the forward,
# and the backward, which FA4 runs with the window its forward saved.
TE_FA4_ENTRY_POINTS = ("flash_attn_func_v4", "flash_attn_varlen_func_v4")
_MARK = "_miles_agent_fa4_window"


def te_window_to_fa4(window_size: Any) -> Any:
    """Each negative (TE: unbounded) side of a window pair -> None (FA4: unbounded); anything else unchanged."""
    if window_size is None:
        return None
    return tuple(None if side is not None and side < 0 else side for side in window_size)


def wrap_te_fa4_entry_points() -> list[str]:
    """Rebind TE's FA4 entry points to translate window_size; the names wrapped by this call."""
    try:
        backends = importlib.import_module(TE_BACKENDS_MODULE)
    except ImportError:
        return []
    wrapped = []
    for name in TE_FA4_ENTRY_POINTS:
        func = getattr(backends, name, None)  # TE releases before FA4 support, or FA4 not installed: None / absent
        if func is None or getattr(func, _MARK, False):
            continue
        setattr(backends, name, _translating(func))
        wrapped.append(name)
    return wrapped


def fix_te_fa4_window(args: Any = None) -> None:
    """miles' Megatron init hook (custom_init(fn_args)); the args are not read."""
    wrapped = wrap_te_fa4_entry_points()
    if wrapped:
        logger.info(
            f"TE_FA4_WINDOW: {TE_BACKENDS_MODULE}.{{{', '.join(wrapped)}}} pass unbounded window sides as None"
        )
    else:
        logger.info("TE_FA4_WINDOW: nothing to wrap (no TE, no FA4 entry points, or wrapped already)")


def _translating(func: Callable) -> Callable:
    @functools.wraps(func)
    def call(*args, **kwargs):
        if "window_size" in kwargs:
            kwargs["window_size"] = te_window_to_fa4(kwargs["window_size"])
        for side in ("window_size_left", "window_size_right"):
            if kwargs.get(side) is not None and kwargs[side] < 0:
                kwargs[side] = None
        return func(*args, **kwargs)

    setattr(call, _MARK, True)
    return call
