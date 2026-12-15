"""
Outbound calls to third-party services must only carry the user's identity
(name / id / email / role, or the signed JWT) when ENABLE_FORWARD_USER_INFO_HEADERS
is on. Web search providers and the external document loader used to forward it
unconditionally, leaking user identity to services such as Perplexity.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from open_webui.env import (
    FORWARD_USER_INFO_HEADER_JWT,
    FORWARD_USER_INFO_HEADER_USER_EMAIL,
    FORWARD_USER_INFO_HEADER_USER_ID,
    FORWARD_USER_INFO_HEADER_USER_NAME,
    FORWARD_USER_INFO_HEADER_USER_ROLE,
)
from open_webui.retrieval.loaders.external_document import ExternalDocumentLoader
from open_webui.retrieval.web.external import search_external
from open_webui.retrieval.web.microsoft_web_iq import search_microsoft_web_iq
from open_webui.retrieval.web.perplexity_search import search_perplexity_search
from open_webui.retrieval.web.yandex import search_yandex

USER = SimpleNamespace(id='user-123', name='Jane Attorney', email='jane.attorney@example.com', role='user')

IDENTITY_HEADERS = {
    name.lower()
    for name in (
        FORWARD_USER_INFO_HEADER_JWT,
        FORWARD_USER_INFO_HEADER_USER_EMAIL,
        FORWARD_USER_INFO_HEADER_USER_ID,
        FORWARD_USER_INFO_HEADER_USER_NAME,
        FORWARD_USER_INFO_HEADER_USER_ROLE,
    )
}


def _identity_headers_in(headers: dict) -> set[str]:
    return {name for name in headers if name.lower() in IDENTITY_HEADERS}


def _response(body):
    response = MagicMock()
    response.ok = True
    response.json.return_value = body
    return response


def _set_flag(monkeypatch, module: str, enabled: bool, jwt_secret: str = ''):
    monkeypatch.setattr(f'{module}.ENABLE_FORWARD_USER_INFO_HEADERS', enabled)
    # include_user_info_headers() switches to a JWT when this is set; pin it so the test is hermetic.
    monkeypatch.setattr('open_webui.utils.headers.FORWARD_USER_INFO_HEADER_JWT_SECRET', jwt_secret)


# ---------------------------------------------------------------------------
# Perplexity Search (the provider used in production)
# ---------------------------------------------------------------------------

PERPLEXITY_MODULE = 'open_webui.retrieval.web.perplexity_search'


def _perplexity_headers(user) -> dict:
    with patch('requests.request', return_value=_response({'results': []})) as mock_request:
        search_perplexity_search('test-key', 'a confidential query', 3, user=user)
    mock_request.assert_called_once()
    return mock_request.call_args.kwargs['headers']


@pytest.mark.parametrize('jwt_secret', ['', 'signing-secret'], ids=['plain-headers', 'jwt-mode'])
def test_perplexity_sends_no_user_headers_when_flag_is_off(monkeypatch, jwt_secret):
    _set_flag(monkeypatch, PERPLEXITY_MODULE, enabled=False, jwt_secret=jwt_secret)

    headers = _perplexity_headers(USER)

    assert _identity_headers_in(headers) == set()
    assert not any(USER.email in str(value) or USER.name in str(value) for value in headers.values())
    # The request itself is otherwise unchanged.
    assert headers['Authorization'] == 'Bearer test-key'


def test_perplexity_sends_user_headers_when_flag_is_on(monkeypatch):
    _set_flag(monkeypatch, PERPLEXITY_MODULE, enabled=True)

    headers = _perplexity_headers(USER)

    assert headers[FORWARD_USER_INFO_HEADER_USER_NAME] == USER.name
    assert headers[FORWARD_USER_INFO_HEADER_USER_ID] == USER.id
    assert headers[FORWARD_USER_INFO_HEADER_USER_EMAIL] == USER.email
    assert headers[FORWARD_USER_INFO_HEADER_USER_ROLE] == USER.role


def test_perplexity_sends_jwt_when_flag_is_on_and_secret_is_set(monkeypatch):
    _set_flag(monkeypatch, PERPLEXITY_MODULE, enabled=True, jwt_secret='signing-secret')

    headers = _perplexity_headers(USER)

    assert FORWARD_USER_INFO_HEADER_JWT in headers
    assert FORWARD_USER_INFO_HEADER_USER_EMAIL not in headers


def test_perplexity_sends_no_user_headers_when_flag_is_on_but_no_user(monkeypatch):
    _set_flag(monkeypatch, PERPLEXITY_MODULE, enabled=True)

    assert _identity_headers_in(_perplexity_headers(None)) == set()


# ---------------------------------------------------------------------------
# Other callers that had the same missing gate
# ---------------------------------------------------------------------------


def _external_search_headers(user, tmp_path) -> dict:
    request = SimpleNamespace(state=SimpleNamespace(chat_id=None))
    with patch('requests.post', return_value=_response([])) as mock_post:
        search_external(request, 'https://search.example.com', 'test-key', 'query', 3, user=user)
    mock_post.assert_called_once()
    return mock_post.call_args.kwargs['headers']


def _yandex_headers(user, tmp_path) -> dict:
    request = SimpleNamespace(state=SimpleNamespace(chat_id=None))
    with patch('requests.post', return_value=_response({})) as mock_post:
        search_yandex(request, 'https://yandex.example.com', 'test-key', '', 'query', 3, user=user)
    mock_post.assert_called_once()
    return mock_post.call_args.kwargs['headers']


def _microsoft_web_iq_headers(user, tmp_path) -> dict:
    with patch('requests.post', return_value=_response({'webResults': []})) as mock_post:
        search_microsoft_web_iq('https://iq.example.com', 'test-key', 'query', 3, user=user)
    mock_post.assert_called_once()
    return mock_post.call_args.kwargs['headers']


def _external_document_loader_headers(user, tmp_path) -> dict:
    file_path = tmp_path / 'doc.txt'
    file_path.write_text('hello')
    loader = ExternalDocumentLoader(str(file_path), 'https://loader.example.com', 'test-key', user=user)
    with patch('requests.put', return_value=_response({'page_content': 'hello', 'metadata': {}})) as mock_put:
        loader.load()
    mock_put.assert_called_once()
    return mock_put.call_args.kwargs['headers']


GATED_CALLERS = [
    pytest.param('open_webui.retrieval.web.external', _external_search_headers, id='external-search'),
    pytest.param('open_webui.retrieval.web.yandex', _yandex_headers, id='yandex'),
    pytest.param('open_webui.retrieval.web.microsoft_web_iq', _microsoft_web_iq_headers, id='microsoft-web-iq'),
    pytest.param(
        'open_webui.retrieval.loaders.external_document',
        _external_document_loader_headers,
        id='external-document-loader',
    ),
]


@pytest.mark.parametrize(('module', 'get_headers'), GATED_CALLERS)
def test_caller_sends_no_user_headers_when_flag_is_off(monkeypatch, tmp_path, module, get_headers):
    _set_flag(monkeypatch, module, enabled=False)

    assert _identity_headers_in(get_headers(USER, tmp_path)) == set()


@pytest.mark.parametrize(('module', 'get_headers'), GATED_CALLERS)
def test_caller_sends_user_headers_when_flag_is_on(monkeypatch, tmp_path, module, get_headers):
    _set_flag(monkeypatch, module, enabled=True)

    headers = get_headers(USER, tmp_path)

    assert headers[FORWARD_USER_INFO_HEADER_USER_EMAIL] == USER.email
    assert headers[FORWARD_USER_INFO_HEADER_USER_NAME] == USER.name
