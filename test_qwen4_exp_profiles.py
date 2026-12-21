"""The two `qwen4exp` checkpoint profiles: their inventories and the decisions carried by each."""

import pytest

from qwen4_exp_profiles import PROFILES, QWEN4_35B, QWEN38_FLASH_NEXT, Qwen4ExpProfile


@pytest.mark.parametrize("profile", PROFILES, ids=lambda p: p.name)
def test_the_inventories_are_internally_consistent(profile: Qwen4ExpProfile) -> None:
    # Plain head norms: two attention Q/K norms and two indexer Q/K norms per indexed layer.
    assert profile.plain_rmsnorms == 4 * profile.qsa_layers
    assert profile.gated_rmsnorms == profile.gated_delta_net_layers
    assert profile.qsa_layers + profile.gated_delta_net_layers == profile.decoder_layers
    # One hyper-connection per attention block, one per MLP block, and the output mixer.
    assert profile.hyper_connections == 2 * profile.decoder_layers + 1
    assert profile.hyper_connection_rmsnorms == profile.hyper_connections
    assert profile.grouped_rmsnorms == 3
    # One expert module per decoder layer, and every routed bank is one wrapper factor pair.
    assert profile.expert_modules == profile.expert_wrappers == profile.decoder_layers
    assert (
        profile.adapter_tensors
        == 2 * profile.ordinary_wrappers + 4 * profile.expert_wrappers
    )
    assert profile.gguf_embeddings == 2
    assert profile.expert_prior in {"qwen3.8-learned", "qwen4-35b-learned"}


def test_the_two_checkpoints_differ_where_the_architecture_allows_it() -> None:
    assert QWEN38_FLASH_NEXT.decoder_layers == 48
    assert QWEN38_FLASH_NEXT.qsa_layers == 12
    assert QWEN38_FLASH_NEXT.hidden_size == 2560
    assert QWEN38_FLASH_NEXT.query_heads == 24
    assert QWEN38_FLASH_NEXT.router_experts == 512
    assert QWEN38_FLASH_NEXT.router_top_k == 10
    assert QWEN38_FLASH_NEXT.ple_table_quant_type == 20
    assert QWEN38_FLASH_NEXT.expert_prior == "qwen3.8-learned"
    assert QWEN38_FLASH_NEXT.routed_experts_mmb is False
    # Qwen3.8-Flash-Next stores its hyper-connection projections in BF16 and its PLE key projection
    # packed, so the frozen packed-MMQ patch serves exactly that one projection.
    assert QWEN38_FLASH_NEXT.frozen_packed_mmq == 1

    assert QWEN4_35B.decoder_layers == 40
    assert QWEN4_35B.qsa_layers == 10
    assert QWEN4_35B.hidden_size == 2048
    assert QWEN4_35B.hc_lowrank == 256
    assert QWEN4_35B.query_heads == 16
    assert QWEN4_35B.router_experts == 256
    assert QWEN4_35B.router_top_k == 8
    assert QWEN4_35B.ple_table_quant_type == 8
    assert QWEN4_35B.ple_table_rows == 160_003_584
    assert QWEN4_35B.ple_table_dim == 128
    assert QWEN4_35B.expert_prior == "qwen4-35b-learned"
    assert QWEN4_35B.routed_experts_mmb is True
    assert QWEN4_35B.ordinary_wrappers == 250
    assert QWEN4_35B.adapter_tensors == 660
    assert QWEN4_35B.trainable_parameters == 235_479_040
    # Both hyper-connection projections of every site are packed Q8_0/Q4_K, plus the two of the
    # output mixer: two per site, 81 sites.
    assert QWEN4_35B.frozen_packed_mmq == 2 * QWEN4_35B.hyper_connections == 162
