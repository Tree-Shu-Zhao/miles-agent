"""miles_agent.te_fa4_window against a stand-in for TE's dot_product_attention.backends module, plus the miles lines
the hook relies on."""

import re
import sys
import types
from pathlib import Path

import pytest

from miles_agent import te_fa4_window
from miles_agent.te_fa4_window import TE_BACKENDS_MODULE, fix_te_fa4_window, te_window_to_fa4

MILES = Path(__file__).resolve().parent.parent / "3rdparty" / "miles"


@pytest.fixture
def backends(monkeypatch):
    """A stand-in TE backends module whose two FA4 entry points record the args they receive."""
    calls = []
    module = types.ModuleType(TE_BACKENDS_MODULE)

    def fa4(name):
        def func(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name

        return func

    module.flash_attn_func_v4 = fa4("func")
    module.flash_attn_varlen_func_v4 = fa4("varlen")
    monkeypatch.setitem(sys.modules, TE_BACKENDS_MODULE, module)
    module.calls = calls
    return module


@pytest.mark.parametrize(
    ("te", "fa4"),
    [
        ((-1, 0), (None, 0)),  # TE's causal window: FA4's causal-only spelling
        ((-1, -1), (None, None)),  # no window
        ((128, 0), (128, 0)),  # a real sliding window passes through
        ((None, 0), (None, 0)),  # already FA4's spelling (a TE with the backport)
        (None, None),
    ],
)
def test_te_window_to_fa4(te, fa4):
    assert te_window_to_fa4(te) == fa4


def test_the_hook_rebinds_both_entry_points_once(backends, caplog):
    caplog.set_level("INFO", logger=te_fa4_window.__name__)
    fix_te_fa4_window(types.SimpleNamespace())
    assert "flash_attn_func_v4, flash_attn_varlen_func_v4" in caplog.text
    assert backends.flash_attn_func_v4("q", "k", "v", causal=True, window_size=(-1, 0)) == "func"
    assert backends.flash_attn_varlen_func_v4("q", window_size=(64, 0), window_size_left=-1) == "varlen"
    assert backends.calls == [
        ("func", ("q", "k", "v"), {"causal": True, "window_size": (None, 0)}),
        ("varlen", ("q",), {"window_size": (64, 0), "window_size_left": None}),
    ]
    # a second actor init in the same process (or a second call) does not stack wrappers
    wrapped = backends.flash_attn_func_v4
    assert te_fa4_window.wrap_te_fa4_entry_points() == []
    assert backends.flash_attn_func_v4 is wrapped
    # calls without a window are untouched
    backends.calls.clear()
    backends.flash_attn_func_v4("q", causal=False)
    assert backends.calls == [("func", ("q",), {"causal": False})]


def test_no_te_or_no_fa4_is_a_no_op(monkeypatch, backends, caplog):
    caplog.set_level("INFO", logger=te_fa4_window.__name__)
    backends.flash_attn_func_v4 = None  # TE leaves the names None without flash-attn-4
    del backends.flash_attn_varlen_func_v4  # a TE release before FA4 support
    fix_te_fa4_window()
    assert backends.flash_attn_func_v4 is None and "nothing to wrap" in caplog.text
    monkeypatch.setitem(sys.modules, TE_BACKENDS_MODULE, None)  # import fails: no TE (CPU installs)
    assert te_fa4_window.wrap_te_fa4_entry_points() == []


def test_miles_runs_the_init_hook_with_one_argument():
    """miles' megatron init loads --custom-megatron-init-path and calls it with the hook's config: the hook takes one
    argument (miles/backends/megatron_utils/initialize.py)."""
    init = (MILES / "miles/backends/megatron_utils/initialize.py").read_text()
    assert "if (x := args.custom_megatron_init_path) is not None:" in init
    assert re.search(r"custom_init = load_function\(x\)\n(.*\n){0,3}\s+custom_init\(fn_args\)\n", init)
    plugins = (MILES / "miles/utils/args/configs/custom_megatron_plugins.py").read_text()
    assert "custom_megatron_init_path: A[" in plugins
