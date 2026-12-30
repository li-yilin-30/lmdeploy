# Copyright (c) OpenMMLab. All rights reserved.
from urllib.parse import urlparse

import pytest

from lmdeploy.vl.media.connection import _load_data_url, load_from_url


class DummyMediaIO:

    def load_base64(self, media_type: str, data: str):
        return {'media_type': media_type, 'data': data}


@pytest.mark.parametrize(
    ('url', 'expected_media_type', 'expected_data'),
    [
        ('data:image/png;base64,AAAA', 'image/png', 'AAAA'),
        ('data:image/png;charset=utf-8;base64,AAAA', 'image/png', 'AAAA'),
        ('data:image/png;foo=bar;baz=1;base64,AAAA', 'image/png', 'AAAA'),
        ('data:/video/jpeg;charset=utf-8;base64,BBBB', 'video/jpeg', 'BBBB'),
        ('data:image/webp;name=test.webp;BASE64,CCCC', 'image/webp', 'CCCC'),
        ('data:;base64,DDDD', '', 'DDDD'),
    ],
)
def test_load_data_url_accepts_rfc2397_base64_urls(url, expected_media_type, expected_data):
    io = DummyMediaIO()
    expected = {'media_type': expected_media_type, 'data': expected_data}
    assert _load_data_url(urlparse(url), io) == expected
    assert load_from_url(url, io) == expected


@pytest.mark.parametrize(
    'url',
    [
        'data:image/png;notbase64,AAAA',
        'data:image/png;charset=utf-8,hello',
        'data:image/png;base64;foo=bar,AAAA',
    ],
)
def test_load_data_url_rejects_non_base64_encoding(url):
    with pytest.raises(NotImplementedError, match='Only base64 data URLs are supported'):
        _load_data_url(urlparse(url), DummyMediaIO())


@pytest.mark.parametrize(
    'url',
    [
        'data:image/png;base64,',
        'data:image/png,AAAA',
        'data:missing-comma',
    ],
)
def test_load_data_url_rejects_malformed_urls(url):
    with pytest.raises(ValueError, match='Invalid data URL'):
        _load_data_url(urlparse(url), DummyMediaIO())
