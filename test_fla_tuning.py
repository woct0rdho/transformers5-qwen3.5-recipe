"""The FLA tables are geometry-keyed, structurally valid, and still name kernels fla defines.

The runtime coverage gate (`~/tmp/test_no_unsloth/check_fla_table.py`) is what proves that every
autotuner key one GDN layer asks for is answered by the installed table: it needs a GPU and a
checkpoint, so it stays a script. These tests pin the parts that are true without running a kernel:
- the two tables are well formed and free of duplicate `(kernel, key)` pairs,
- the 32-value-head families install the same table, because Qwen3.6-35B-A3B and Qwen4-35B-A3B share
  the GatedDeltaNet geometry exactly (16 key heads, 32 value heads, dims 128, conv 4),
- `require_complete_qwen4_exp_fla` still distinguishes "table not installed" from "installed and used",
- every kernel the tables name is still defined by the installed fla release. A fla update that renames a
  kernel (or changes its autotune key) breaks the table silently, because the step keeps running FLA's
  own autotuning for that kernel. The name check catches the rename half of that failure cheaply.
"""

from pathlib import Path

import fla
import pytest

import fla_tuning

TABLES = ("_GDN_CONFIGS_32_VALUE_HEADS", "_GDN_CONFIGS_48_VALUE_HEADS")


def test_tables_are_well_formed():
    for name in TABLES:
        entries = getattr(fla_tuning, name)
        assert entries, name
        keys = [(entry[0], entry[1]) for entry in entries]
        assert len(keys) == len(set(keys)), f"{name} has duplicate (kernel, key) pairs"
        for kernel, cache_key, config in entries:
            assert isinstance(kernel, str) and kernel
            assert isinstance(cache_key, tuple) and cache_key
            assert set(config) == {"kwargs", "num_warps", "num_stages", "num_ctas"}
            assert config["num_warps"] >= 1 and config["num_stages"] >= 1


def test_the_32_value_head_families_share_one_table():
    fla_tuning._FLA_TABLE.clear()
    assert fla_tuning.configure_qwen35_fla() == len(
        fla_tuning._GDN_CONFIGS_32_VALUE_HEADS
    )
    qwen35_keys = set(fla_tuning._FLA_TABLE)
    fla_tuning._FLA_TABLE.clear()
    assert fla_tuning.configure_qwen4_35b_fla() == len(
        fla_tuning._GDN_CONFIGS_32_VALUE_HEADS
    )
    assert set(fla_tuning._FLA_TABLE) == qwen35_keys
    fla_tuning._FLA_TABLE.clear()
    assert fla_tuning.configure_qwen4_exp_fla() == len(
        fla_tuning._GDN_CONFIGS_48_VALUE_HEADS
    )
    fla_tuning._FLA_TABLE.clear()


def test_require_complete_rejects_an_unused_table():
    fla_tuning._FLA_TABLE.clear()
    fla_tuning._FLA_APPLIED.clear()
    configured = fla_tuning.configure_qwen4_exp_fla()
    with pytest.raises(RuntimeError, match="no tuned GatedDeltaNet config was applied"):
        fla_tuning.require_complete_qwen4_exp_fla(configured)


def test_require_complete_reports_the_entries_a_step_used():
    fla_tuning._FLA_TABLE.clear()
    fla_tuning._FLA_APPLIED.clear()
    configured = fla_tuning.configure_qwen4_exp_fla()
    kernel, cache_key, config = fla_tuning._GDN_CONFIGS_48_VALUE_HEADS[0]
    fla_tuning._FLA_APPLIED.add((kernel, cache_key))
    report = fla_tuning.require_complete_qwen4_exp_fla(configured)
    assert report == {
        "table_entries": configured,
        "entries_used": 1,
        "kernels_used": [kernel],
    }
    assert config is not None
    fla_tuning._FLA_TABLE.clear()
    fla_tuning._FLA_APPLIED.clear()


def test_every_table_kernel_is_defined_by_the_installed_fla():
    root = Path(fla.__file__).parent
    source = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore") for path in root.rglob("*.py")
    )
    missing = sorted(
        {
            kernel
            for name in TABLES
            for kernel, _, _ in getattr(fla_tuning, name)
            if f"def {kernel}(" not in source
        }
    )
    assert not missing, f"the installed fla no longer defines {missing}"
