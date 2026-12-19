import pytest

import requests
from requests.adapters import BaseAdapter


URL = 'http://example.invalid/get'


class _Sent(Exception):
    pass


class _CaptureAdapter(BaseAdapter):
    """Adapter that records the outgoing request instead of sending it."""

    def __init__(self):
        super(_CaptureAdapter, self).__init__()
        self.request = None

    def send(self, request, **kwargs):
        self.request = request
        raise _Sent()

    def close(self):
        pass


def _send_and_capture(session, method='GET', url=URL, **kwargs):
    adapter = _CaptureAdapter()
    session.trust_env = False
    session.mount('http://', adapter)
    with pytest.raises(_Sent):
        session.request(method, url, **kwargs)
    return adapter.request


def test_session_header_set_to_none_is_not_prepared():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert 'Accept-Encoding' not in prep.headers


def test_session_header_set_to_none_is_not_sent():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    sent = _send_and_capture(ses)
    assert 'Accept-Encoding' not in sent.headers
    for value in sent.headers.values():
        assert value != 'None'
        assert value is not None


def test_other_session_defaults_still_sent():
    ses = requests.Session()
    user_agent = ses.headers['User-Agent']
    accept = ses.headers['Accept']
    ses.headers['Accept-Encoding'] = None
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert prep.headers['User-Agent'] == user_agent
    assert prep.headers['Accept'] == accept


def test_custom_session_header_set_to_none_is_not_sent():
    ses = requests.Session()
    ses.headers['X-Custom'] = None
    ses.headers['X-Kept'] = 'kept'
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert 'X-Custom' not in prep.headers
    assert prep.headers['X-Kept'] == 'kept'


def test_session_none_header_is_case_insensitive():
    ses = requests.Session()
    ses.headers['accept-encoding'] = None
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert 'Accept-Encoding' not in prep.headers
    assert 'accept-encoding' not in prep.headers


def test_request_header_overrides_session_none():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    req = requests.Request('GET', URL, headers={'Accept-Encoding': 'gzip'})
    prep = ses.prepare_request(req)
    assert prep.headers['Accept-Encoding'] == 'gzip'


def test_request_level_none_still_removes_session_header():
    ses = requests.Session()
    ses.headers['X-Session'] = 'value'
    req = requests.Request('GET', URL, headers={'X-Session': None})
    prep = ses.prepare_request(req)
    assert 'X-Session' not in prep.headers


def test_none_in_both_session_and_request_is_not_sent():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    sent = _send_and_capture(ses, headers={'Accept-Encoding': None})
    assert 'Accept-Encoding' not in sent.headers


def test_all_default_headers_set_to_none():
    ses = requests.Session()
    names = list(ses.headers.keys())
    assert names
    for name in names:
        ses.headers[name] = None
    prep = ses.prepare_request(requests.Request('GET', URL))
    for name in names:
        assert name not in prep.headers


def test_session_header_none_with_extra_request_headers():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    sent = _send_and_capture(ses, headers={'X-Request': 'abc'})
    assert sent.headers['X-Request'] == 'abc'
    assert 'Accept-Encoding' not in sent.headers


def test_session_params_with_none_value_not_sent():
    ses = requests.Session()
    ses.params = {'drop': None, 'keep': '1'}
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert 'keep=1' in prep.url
    assert 'drop' not in prep.url


def test_session_headers_unchanged_after_prepare():
    ses = requests.Session()
    ses.headers['Accept-Encoding'] = None
    ses.prepare_request(requests.Request('GET', URL))
    prep = ses.prepare_request(requests.Request('GET', URL))
    assert 'Accept-Encoding' not in prep.headers
    assert 'User-Agent' in prep.headers
