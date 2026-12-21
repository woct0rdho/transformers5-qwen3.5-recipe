"""Per-checkpoint expectations and decisions for the `qwen4exp` architecture.

Two checkpoints of one architecture are trained here: `Qwen3.8-Flash-Next` (48 layers, 24 query
heads, 512 experts top-10, a 61.85 GiB resident set) and `Qwen4-35B-A3B` (40 layers, 16 query
heads, 256 experts top-8, a 10.60 GiB resident set with the PLE table on disk). They share every
module and kernel. Only the inventories, the PLE table's quantized block geometry and a few
per-checkpoint decisions differ.

Geometry that can be read from the model or its config is read there by the code that needs it.
This module carries only what cannot be derived: the expected inventories a gate fails closed on,
the table geometry the audit checks against the checkpoint header, and the decisions that have no
runtime witness (which expert prior a checkpoint is trained under, whether its routed banks are
prepacked for the MMB kernels, which frozen projections own the native packed MMQ forward).

Every `configure_*` and `require_*` function in the Qwen4-Exp modules takes
`profile: Qwen4ExpProfile = QWEN38_FLASH_NEXT`. That default is what keeps the Qwen3.8 path on the
numbers it was accepted with. The second checkpoint calls the same code with `QWEN4_35B`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen4ExpProfile:
    """One `qwen4exp` checkpoint's expected inventory and the decisions it is trained under."""

    name: str

    # Decoder stack. `qsa_layers` is the indexed-attention count and `gated_delta_net_layers` the
    # rest of the decoder layers.
    decoder_layers: int
    qsa_layers: int
    gated_delta_net_layers: int

    # Hidden geometry: the residual width, the attention head counts and the hyper-connection
    # stream (`hc_count` streams and `hc_lowrank` mixing rank, widening the stream to
    # `hc_count * hidden_size`).
    hidden_size: int
    query_heads: int
    kv_heads: int
    hc_count: int
    hc_lowrank: int

    # Norm inventories. `plain_rmsnorms` is the Liger-served attention/indexer head norms,
    # `gated_rmsnorms` the recurrent gated norms `gdn_core` runs itself, `grouped_rmsnorms` the
    # three PLE norms and `hyper_connection_rmsnorms` the grouped norms the hyper-connection
    # forward owns (also the number of hyper-connection sites).
    plain_rmsnorms: int
    gated_rmsnorms: int
    grouped_rmsnorms: int
    hyper_connection_rmsnorms: int
    hyper_connections: int

    # Module graph counts the load gate derives from the checkpoint header and the model.
    gguf_linears: int
    indexer_linears: int
    gguf_embeddings: int
    expert_modules: int

    # Adapter surface and frozen-projection wiring.
    ordinary_wrappers: int
    expert_wrappers: int
    adapter_tensors: int
    trainable_parameters: int
    native_mmq_ordinary_wrappers: int
    # Packed `GgufLinear` projections executed natively through the frozen-MMQ patch: this
    # checkpoint's `ple.key_proj`, plus the hyper-connection projections when they are packed.
    frozen_packed_mmq: int

    # GatedDeltaNet value-head layout. `top_level` counts reorders dropped from converter
    # operations, `post_ops` the ones carried inside a `Split.post_ops` of a fused source tensor.
    value_reorders_top_level: int
    value_reorders_post_ops: int

    # PLE n-gram table: the geometry of the quantized payload the loader leaves in the file.
    ple_table_rows: int
    ple_table_dim: int
    ple_table_quant_type: int
    # Zero-based decoder layer index of the single PLE site.
    ple_layer_index: int
    ple_ngram_size: int
    ple_heads_per_ngram: int

    # LM head and router.
    lm_head_quant_type: int
    router_experts: int
    router_top_k: int

    # Per-checkpoint decisions.
    expert_prior: str
    # Whether the routed-expert banks are converted to the prepacked MMB layout at load. Only the
    # kernels and shapes of `QWEN4_35B` are deployed for MMB. The other checkpoint stays on grouped
    # MMQ for every routed key.
    routed_experts_mmb: bool


QWEN38_FLASH_NEXT = Qwen4ExpProfile(
    name="Qwen3.8-Flash-Next",
    decoder_layers=48,
    qsa_layers=12,
    gated_delta_net_layers=36,
    hidden_size=2560,
    query_heads=24,
    kv_heads=2,
    hc_count=4,
    hc_lowrank=320,
    plain_rmsnorms=48,
    gated_rmsnorms=36,
    grouped_rmsnorms=3,
    hyper_connection_rmsnorms=97,
    hyper_connections=97,
    gguf_linears=737,
    indexer_linears=12,
    gguf_embeddings=2,
    expert_modules=48,
    ordinary_wrappers=300,
    expert_wrappers=48,
    adapter_tensors=792,
    trainable_parameters=699_678_720,
    native_mmq_ordinary_wrappers=300,
    frozen_packed_mmq=1,
    value_reorders_top_level=8,
    value_reorders_post_ops=4,
    ple_table_rows=320_001_536,
    ple_table_dim=160,
    ple_table_quant_type=20,
    ple_layer_index=1,
    ple_ngram_size=3,
    ple_heads_per_ngram=8,
    lm_head_quant_type=13,
    router_experts=512,
    router_top_k=10,
    expert_prior="qwen3.8-learned",
    routed_experts_mmb=False,
)

QWEN4_35B = Qwen4ExpProfile(
    name="Qwen4-35B-A3B",
    decoder_layers=40,
    qsa_layers=10,
    gated_delta_net_layers=30,
    hidden_size=2048,
    query_heads=16,
    kv_heads=2,
    hc_count=4,
    hc_lowrank=256,
    plain_rmsnorms=40,
    gated_rmsnorms=30,
    grouped_rmsnorms=3,
    hyper_connection_rmsnorms=81,
    hyper_connections=81,
    gguf_linears=615,
    indexer_linears=10,
    gguf_embeddings=2,
    expert_modules=40,
    ordinary_wrappers=250,
    expert_wrappers=40,
    adapter_tensors=660,
    trainable_parameters=235_479_040,
    native_mmq_ordinary_wrappers=250,
    frozen_packed_mmq=162,
    value_reorders_top_level=8,
    value_reorders_post_ops=4,
    ple_table_rows=160_003_584,
    ple_table_dim=128,
    ple_table_quant_type=8,
    ple_layer_index=1,
    ple_ngram_size=3,
    ple_heads_per_ngram=8,
    lm_head_quant_type=13,
    router_experts=256,
    router_top_k=8,
    expert_prior="qwen4-35b-learned",
    routed_experts_mmb=True,
)

PROFILES = (QWEN38_FLASH_NEXT, QWEN4_35B)
