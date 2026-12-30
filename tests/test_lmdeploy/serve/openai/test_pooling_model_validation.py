# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from lmdeploy.serve.openai.endpoints.auxiliary import register
from lmdeploy.serve.openai.protocol import PoolingRequest


class DummyRewardEngine:

    def __init__(self):
        self.model_name = 'served-reward-model'
        self.tokenizer = SimpleNamespace(encode=Mock(return_value=[1, 2, 3]))
        self.calls = []

    async def async_get_reward_score(self, input_ids):
        self.calls.append(input_ids)
        return [0.125 for _ in input_ids]


def _make_pooling_endpoint():
    engine = DummyRewardEngine()
    ctx = SimpleNamespace(
        async_engine=engine,
        engine_config=SimpleNamespace(adapters={'registered-adapter': '/path/to/adapter'}),
    )
    router = APIRouter()
    register(router, ctx)
    endpoint = next(r for r in router.routes if r.path == '/pooling').endpoint
    return endpoint, engine


@pytest.mark.parametrize('bad_model', ['nonexistent-model', '', 'registered-adapter'])
def test_pooling_rejects_unsupported_model_with_404(bad_model):
    endpoint, engine = _make_pooling_endpoint()
    resp = asyncio.run(endpoint(PoolingRequest(model=bad_model, input='hello')))
    assert isinstance(resp, JSONResponse)
    assert resp.status_code == HTTPStatus.NOT_FOUND
    body = json.loads(resp.body)
    assert f'The model {bad_model!r} does not exist.' in body['message']
    engine.tokenizer.encode.assert_not_called()
    assert engine.calls == []


@pytest.mark.parametrize('kwargs', [{}, {'model': None}, {'model': 'served-reward-model'}])
def test_pooling_accepts_default_and_served_model(kwargs):
    endpoint, engine = _make_pooling_endpoint()
    result = asyncio.run(endpoint(PoolingRequest(input='hello', **kwargs)))
    assert isinstance(result, dict)
    assert result['model'] == engine.model_name
    assert result['data'] == [{'index': 0, 'object': 'pooling', 'data': 0.125}]
    assert engine.calls == [[[1, 2, 3]]]
