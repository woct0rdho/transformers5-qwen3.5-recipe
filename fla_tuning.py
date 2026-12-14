"""Pretuned gfx1151 FLA autotune winners, for measuring the FLA baseline.

The GatedDeltaNet training path does not run FLA: `gdn_core.py` replaces its whole chunk rule, and
`configure_fused_preparation` installs that instead. What this module is for now is the other side of
the comparison. Any claim that our GDN kernels are faster than FLA's has to beat FLA at its best, and
FLA's best is these tables: `~/tmp/test_no_unsloth/bench_gdn_layer.py` installs the matching geometry's
table before it times its `fla_layer` arm, so the baseline is the tuned one and not whatever FLA's
autotuner happens to pick. Nothing in the trainers or the audits calls `configure_*_fla`.

The rest of this docstring describes the tables themselves.

Each table is a set of `(kernel name, exact Triton cache key, config)` entries, injected from
`Autotuner.run` before Triton benchmarks anything. Keying on the kernel name and Triton's own cache key
keeps the tables independent of how a kernel was imported, which matters because the hub `kernels`
package loads its own copies of these FLA kernels lazily inside a loader closure, so no importable module
exposes those `Autotuner` objects. Only exact keys are populated, so different dimensions, dtypes,
recurrent-state modes, or variable-length modes retain FLA's normal autotuning behavior.

A table is a property of the GatedDeltaNet geometry, not of a model:

| Table | 16 key heads, 32 value heads, dims 128, conv 4 | 16 key heads, 48 value heads, dims 128, conv 4 |
| --- | --- | --- |
| `_GDN_CONFIGS_32_VALUE_HEADS` | Qwen3.6-35B-A3B, Qwen4-35B-A3B | |
| `_GDN_CONFIGS_48_VALUE_HEADS` | | Qwen3.8-Flash-Next |

Two models that share the geometry produce the same Triton keys and the same measured winners, so they
share the table: `configure_qwen35_fla()` and `configure_qwen4_35b_fla()` install the 32-value-head one,
`configure_qwen4_exp_fla()` installs the 48-value-head one.

For every kernel whose key omits the batch (all but the chunk-local cumsum kernel) one entry serves
physical B1/B4/B16, and it was chosen to minimize the total measured time over the three. The per-batch
cost of that single choice is recorded in `docs/fla_autotune_table_tuning.md`.

The keys belong to the installed fla release. When a fla update changes a kernel's signature or its
autotune key, the keys change, every entry for that kernel stops matching, and the tuned configuration
silently stops being used while the step still passes any "some entry was applied" check. Re-derive the
tables against the new release and run `~/tmp/test_no_unsloth/check_fla_table.py`, which asks one GDN
layer per family and batch for its keys and fails on any key the table does not answer.
"""

from typing import Any

import triton
from triton.runtime.autotuner import Autotuner

# GatedDeltaNet at the 32-value-head geometry: Qwen3.6-35B-A3B and Qwen4-35B-A3B both have 16 key
# heads, 32 value heads, head dims 128, conv 4 and chunk 64, so they produce identical Triton cache
# keys and the same measured winners - one table serves both. Every kernel whose key omits the batch
# (all but the cumsum kernel) is one entry for B1/B4/B16, chosen to minimize the total measured time
# across the three. The campaign report records the per-batch cost of that choice.
_GDN_CONFIGS_32_VALUE_HEADS: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...] = (
    (
        "chunk_bwd_kernel_dv_local",
        (
            16,
            32,
            128,
            128,
            64,
            32,
            32,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {"kwargs": {}, "num_warps": 2, "num_stages": 2, "num_ctas": 1},
    ),
    (
        "chunk_fwd_kernel_o",
        (
            16,
            32,
            128,
            128,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {
            "kwargs": {"BK": 32, "BV": 128},
            "num_warps": 4,
            "num_stages": 2,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
        (
            16,
            32,
            128,
            128,
            64,
            True,
            False,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {"kwargs": {"BV": 32}, "num_warps": 8, "num_stages": 1, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_bwd_kernel_wy_dqkg",
        (
            64,
            32,
            False,
            128,
            128,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {
            "kwargs": {"BK": 32, "BV": 32},
            "num_warps": 8,
            "num_stages": 1,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        (
            16,
            32,
            128,
            128,
            64,
            True,
            False,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {"kwargs": {"BV": 32}, "num_warps": 8, "num_stages": 2, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_inter_solve",
        (
            16,
            32,
            128,
            128,
            64,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {
            "kwargs": {"BK": 64, "BV": 64},
            "num_warps": 2,
            "num_stages": 1,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk",
        (
            16,
            32,
            128,
            64,
            True,
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"kwargs": {"BK": 64}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_wy",
        (
            16,
            32,
            128,
            128,
            64,
            64,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"kwargs": {}, "num_warps": 2, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (1, 32, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 4, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (1, 32, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 4, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (4, 32, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (4, 32, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (16, 32, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (16, 32, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "l2norm_bwd_kernel",
        (128, "torch.bfloat16", "torch.float32", "torch.bfloat16", "torch.bfloat16"),
        {"kwargs": {"BT": 16}, "num_warps": 16, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "l2norm_fwd_kernel",
        (128, "torch.bfloat16", "torch.bfloat16", "torch.float32"),
        {"kwargs": {"BT": 16}, "num_warps": 16, "num_stages": 3, "num_ctas": 1},
    ),
)

_GDN_CONFIGS_48_VALUE_HEADS: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...] = (
    (
        "chunk_bwd_kernel_dv_local",
        (
            16,
            48,
            128,
            128,
            64,
            32,
            32,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {"kwargs": {}, "num_warps": 2, "num_stages": 2, "num_ctas": 1},
    ),
    (
        "chunk_fwd_kernel_o",
        (
            16,
            48,
            128,
            128,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {
            "kwargs": {"BK": 32, "BV": 128},
            "num_warps": 4,
            "num_stages": 2,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
        (
            16,
            48,
            128,
            128,
            64,
            True,
            False,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {"kwargs": {"BV": 32}, "num_warps": 8, "num_stages": 1, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_bwd_kernel_wy_dqkg",
        (
            64,
            48,
            False,
            128,
            128,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {
            "kwargs": {"BK": 32, "BV": 32},
            "num_warps": 8,
            "num_stages": 1,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        (
            16,
            48,
            128,
            128,
            64,
            True,
            False,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
        ),
        {"kwargs": {"BV": 32}, "num_warps": 8, "num_stages": 2, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_inter_solve",
        (
            16,
            48,
            128,
            128,
            64,
            True,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
        ),
        {
            "kwargs": {"BK": 32, "BV": 32},
            "num_warps": 4,
            "num_stages": 2,
            "num_ctas": 1,
        },
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk",
        (
            16,
            48,
            128,
            64,
            True,
            "torch.bfloat16",
            "torch.float32",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"kwargs": {"BK": 64}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_gated_delta_rule_fwd_kernel_wy",
        (
            16,
            48,
            128,
            128,
            64,
            64,
            64,
            False,
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.bfloat16",
            "torch.float32",
        ),
        {"kwargs": {}, "num_warps": 2, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (1, 48, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (1, 48, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (4, 48, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (4, 48, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (16, 48, 64, False, False, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "chunk_local_cumsum_scalar_kernel",
        (16, 48, 64, False, True, "torch.float32", "torch.float32"),
        {"kwargs": {}, "num_warps": 1, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "l2norm_bwd_kernel",
        (128, "torch.bfloat16", "torch.float32", "torch.bfloat16", "torch.bfloat16"),
        {"kwargs": {"BT": 16}, "num_warps": 16, "num_stages": 3, "num_ctas": 1},
    ),
    (
        "l2norm_fwd_kernel",
        (128, "torch.bfloat16", "torch.bfloat16", "torch.float32"),
        {"kwargs": {"BT": 16}, "num_warps": 16, "num_stages": 3, "num_ctas": 1},
    ),
)


_FLA_TABLE: dict[tuple[str, tuple], triton.Config] = {}
# (kernel, key after the head count) -> {head count: config}, so a served call can find the row that was
# recorded for the same geometry before the tiled value-head patch broadcast query and key.
_FLA_TABLE_BY_TAIL: dict[tuple[str, tuple], dict[Any, triton.Config]] = {}
_FLA_APPLIED: set[tuple[str, tuple]] = set()
_STATE: dict[str, Any] = {"hooks_installed": False}


def _triton_config(values: dict[str, Any]) -> triton.Config:
    return triton.Config(
        dict(values["kwargs"]),
        num_warps=values["num_warps"],
        num_stages=values["num_stages"],
        num_ctas=1,
    )


def _fla_triton_key(autotuner: Autotuner, args: tuple, kwargs: dict) -> tuple:
    """Triton's own cache key computation for one autotuner call."""
    all_args = {**dict(zip(autotuner.arg_names, args)), **kwargs}
    named = {
        name: value for name, value in all_args.items() if name in autotuner.arg_names
    }
    key = [named[name] for name in autotuner.keys if name in named]
    for value in named.values():
        if hasattr(value, "dtype"):
            key.append(str(value.dtype))
    return tuple(key)


def _table_key_entry(kernel_name: str, cache_key: tuple, config: triton.Config) -> None:
    """Store one row, in the exact table and in the head-count index beside it."""

    _FLA_TABLE[(kernel_name, cache_key)] = config
    if len(cache_key) >= 2:
        _FLA_TABLE_BY_TAIL.setdefault((kernel_name, cache_key[1:]), {})[
            cache_key[0]
        ] = config


def _resolve_entry(kernel_name: str, cache_key: tuple) -> triton.Config | None:
    """The row that answers one call, exact key first and the broadcast geometry second.

    Triton's cache key for every kernel in this family starts with `(H, HV)`: the query and key head
    count, then the value head count. The tiled value-head patch expands query and key to the value heads
    before the cells run, so a served call carries the value head count in that first entry while the
    recorded rows carry the key head count. Everything else in the key is the same call, and a tile that
    wins for one head count wins for the same geometry with the heads broadcast, because the dot shapes
    are unaffected - the forced-tile screens for `chunk_fwd_kernel_o` measured the same winner in both
    arrangements, and the broadcast call is 2x off without this match.

    A row is only reused when its recorded head count divides the call's value head count, which is
    exactly the grouped-value-attention relationship, so a key that is not a head count finds no row.
    """

    entry = _FLA_TABLE.get((kernel_name, cache_key))
    if entry is not None:
        return entry
    if len(cache_key) < 2:
        return None
    candidates = _FLA_TABLE_BY_TAIL.get((kernel_name, cache_key[1:]))
    value_heads = cache_key[1]
    if not candidates or not isinstance(value_heads, int):
        return None
    head_counts = [
        head_count
        for head_count in candidates
        if isinstance(head_count, int)
        and head_count != value_heads
        and head_count > 0
        and value_heads % head_count == 0
    ]
    if not head_counts:
        return None
    return candidates[max(head_counts)]


def _install_fla_table(entries: tuple[tuple[Any, ...], ...]) -> int:
    """Add entries to the shared table and install the injection hook once."""
    for kernel_name, cache_key, config_values in entries:
        _table_key_entry(kernel_name, cache_key, _triton_config(config_values))
    if _STATE["hooks_installed"]:
        return len(entries)
    original_run = Autotuner.run

    def run_with_pretuned_configs(self: Autotuner, *args, **kwargs):
        kernel_name = getattr(self.fn, "__name__", "")
        if kernel_name:
            cache_key = _fla_triton_key(self, args, kwargs)
            entry = _resolve_entry(kernel_name, cache_key)
            if entry is not None and cache_key not in self.cache:
                self.cache[cache_key] = entry
                _FLA_APPLIED.add((kernel_name, cache_key))
        return original_run(self, *args, **kwargs)

    Autotuner.run = run_with_pretuned_configs
    _STATE["hooks_installed"] = True
    return len(entries)


def configure_qwen4_exp_fla() -> int:
    """Preload the 48-value-head GatedDeltaNet winners (Qwen3.8-Flash-Next)."""
    return _install_fla_table(_GDN_CONFIGS_48_VALUE_HEADS)


def configure_qwen35_fla() -> int:
    """Preload the 32-value-head GatedDeltaNet winners (Qwen3.6-35B-A3B)."""
    return _install_fla_table(_GDN_CONFIGS_32_VALUE_HEADS)


def configure_qwen4_35b_fla() -> int:
    """Preload the same 32-value-head table for Qwen4-35B-A3B, which shares that geometry."""
    return _install_fla_table(_GDN_CONFIGS_32_VALUE_HEADS)


def require_complete_qwen4_exp_fla(configured: int) -> dict[str, Any]:
    """Report which tuned entries the step used, failing when none of them were applied.

    A single run reaches the keys of its own batch and of the entry points it exercises, so partial
    coverage of the table is expected. Zero coverage means the table was not wired in.
    """
    if not _STATE["hooks_installed"]:
        raise RuntimeError(
            "configure_qwen4_exp_fla() was not called before the forward pass"
        )
    if not _FLA_APPLIED:
        raise RuntimeError(
            "no tuned GatedDeltaNet config was applied. The table did not match any call"
        )
    return {
        "table_entries": configured,
        "entries_used": len(_FLA_APPLIED),
        "kernels_used": sorted({name for name, _ in _FLA_APPLIED}),
    }
