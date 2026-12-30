# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.default import DefaultOpsBackend
from lmdeploy.pytorch.backends.default.moe import DefaultSoftmaxTopKImpl
from lmdeploy.pytorch.models.deepseek_v2 import MoEGate
from lmdeploy.pytorch.nn.moe import base, route


@pytest.mark.parametrize('n_groups', [0, -1, -2, -3, 2])
def test_default_softmax_topk_accepts_valid_and_non_positive_n_groups(n_groups):
    impl = DefaultSoftmaxTopKImpl(top_k=4, dim=-1, n_groups=n_groups)
    assert impl.n_groups == n_groups


def test_default_softmax_topk_zero_groups_matches_ungrouped_forward():
    logits = torch.tensor([[0.2, 1.5, -0.3, 0.8, 2.1, 0.4]])
    w_zero, idx_zero = DefaultSoftmaxTopKImpl(top_k=2, n_groups=0).forward(logits)
    w_neg, idx_neg = DefaultSoftmaxTopKImpl(top_k=2, n_groups=-1).forward(logits)
    assert torch.equal(idx_zero, idx_neg)
    assert torch.allclose(w_zero, w_neg)


def test_default_softmax_topk_rejects_indivisible_positive_n_groups():
    with pytest.raises(AssertionError, match='cannot be divided'):
        DefaultSoftmaxTopKImpl(top_k=4, dim=-1, n_groups=3)


def _make_moe_gate_config(router_n_groups: int):
    return SimpleNamespace(
        num_experts_per_tok=4,
        n_routed_experts=8,
        routed_scaling_factor=1.0,
        scoring_func='softmax',
        topk_method='greedy',
        n_group=1,
        topk_group=1,
        norm_topk_prob=False,
        router_n_groups=router_n_groups,
        hidden_size=4,
        model_type='deepseek_v2',
        moe_router_dtype=None,
    )


@pytest.fixture
def cpu_moe_backend(monkeypatch):
    monkeypatch.setattr(route, 'get_backend', lambda: DefaultOpsBackend)
    monkeypatch.setattr(base, 'get_backend', lambda: DefaultOpsBackend)


@pytest.mark.usefixtures('cpu_moe_backend')
@pytest.mark.parametrize('router_n_groups', [0, -1, -2, -3, 2])
def test_moe_gate_accepts_valid_and_non_positive_router_n_groups(router_n_groups):
    gate = MoEGate(_make_moe_gate_config(router_n_groups))
    assert gate.router_n_groups == router_n_groups


@pytest.mark.usefixtures('cpu_moe_backend')
def test_moe_gate_rejects_indivisible_positive_router_n_groups():
    with pytest.raises(AssertionError, match='cannot be divided'):
        MoEGate(_make_moe_gate_config(3))
