# -*- coding: utf-8 -*-
"""Tests that byte-string HTTP methods are handled as native strings."""

import io

import pytest

import requests
from requests.adapters import BaseAdapter, HTTPAdapter
from requests.structures import CaseInsensitiveDict


BASE_URL = 'http://example.invalid'


class _Raw(io.BytesIO):
    def release_conn(self):
        pass


def _make_response(request, status=200, headers=None, body=b''):
    resp = requests.Response()
    resp.status_code = status
    resp.headers = CaseInsensitiveDict(headers or {})
    resp.raw = _Raw(body)
    resp.url = request.url
    resp.request = request
    resp.reason = 'OK'
    resp.encoding = 'utf-8'
    return resp


class RecordingAdapter(BaseAdapter):
    """Adapter that records requests instead of touching the network.

    ``redirects`` maps a URL to a (status, location) tuple.
    """

    def __init__(self, redirects=None):
        super(RecordingAdapter, self).__init__()
        self.requests = []
        self.redirects = redirects or {}

    def send(self, request, **kwargs):
        self.requests.append(request)
        if request.url in self.redirects:
            status, location = self.redirects[request.url]
            return _make_response(request, status=status,
                                  headers={'Location': location})
        return _make_response(request, body=b'ok')

    def close(self):
        pass


def _session(adapter):
    s = requests.Session()
    s.mount('http://', adapter)
    return s


def test_session_bytes_get_sends_native_get():
    adapter = RecordingAdapter()
    r = _session(adapter).request(b'GET', BASE_URL + '/get')
    assert r.ok
    assert len(adapter.requests) == 1
    method = adapter.requests[0].method
    assert isinstance(method, str)
    assert method == 'GET'


def test_bytes_method_not_turned_into_repr_string():
    adapter = RecordingAdapter()
    _session(adapter).request(b'GET', BASE_URL + '/get')
    method = adapter.requests[0].method
    assert "b'" not in method
    assert 'B\'' not in method
    assert "'" not in method


def test_lowercase_bytes_method_is_uppercased():
    adapter = RecordingAdapter()
    _session(adapter).request(b'get', BASE_URL + '/get')
    assert adapter.requests[0].method == 'GET'


def test_bytes_post_with_data_matches_str_post():
    adapter_bytes = RecordingAdapter()
    adapter_str = RecordingAdapter()
    _session(adapter_bytes).request(b'POST', BASE_URL + '/post', data={'k': 'v'})
    _session(adapter_str).request('POST', BASE_URL + '/post', data={'k': 'v'})
    pb = adapter_bytes.requests[0]
    ps = adapter_str.requests[0]
    assert pb.method == ps.method == 'POST'
    assert pb.url == ps.url
    assert pb.body == ps.body
    assert pb.headers.get('Content-Type') == ps.headers.get('Content-Type')
    assert pb.headers.get('Content-Length') == ps.headers.get('Content-Length')


def test_various_bytes_methods():
    for method in (b'PUT', b'PATCH', b'DELETE', b'OPTIONS', b'HEAD'):
        adapter = RecordingAdapter()
        _session(adapter).request(method, BASE_URL + '/anything')
        sent = adapter.requests[0].method
        assert isinstance(sent, str)
        assert sent == method.decode('ascii')


def test_str_and_unicode_methods_still_work():
    for method in ('GET', u'GET'):
        adapter = RecordingAdapter()
        r = _session(adapter).request(method, BASE_URL + '/get')
        assert r.ok
        assert adapter.requests[0].method == 'GET'


def test_response_request_method_is_native_string():
    adapter = RecordingAdapter()
    r = _session(adapter).request(b'DELETE', BASE_URL + '/thing')
    assert r.request.method == 'DELETE'
    assert isinstance(r.request.method, str)


def test_module_level_request_accepts_bytes_method(monkeypatch):
    sent = []

    def fake_send(self, request, **kwargs):
        sent.append(request)
        return _make_response(request, body=b'ok')

    monkeypatch.setattr(HTTPAdapter, 'send', fake_send)
    r = requests.request(b'GET', BASE_URL + '/get')
    assert r.ok
    assert len(sent) == 1
    assert sent[0].method == 'GET'


def test_bytes_head_kept_as_head_across_302_redirect():
    adapter = RecordingAdapter(redirects={
        BASE_URL + '/start': (302, BASE_URL + '/end'),
    })
    r = _session(adapter).request(b'HEAD', BASE_URL + '/start')
    assert [p.method for p in adapter.requests] == ['HEAD', 'HEAD']
    assert r.request.method == 'HEAD'
    assert len(r.history) == 1


def test_bytes_post_becomes_get_after_303_redirect():
    adapter = RecordingAdapter(redirects={
        BASE_URL + '/start': (303, BASE_URL + '/end'),
    })
    r = _session(adapter).request(b'POST', BASE_URL + '/start', data={'a': '1'})
    assert [p.method for p in adapter.requests] == ['POST', 'GET']
    assert r.request.url == BASE_URL + '/end'


def test_bytes_put_preserved_across_307_redirect():
    adapter = RecordingAdapter(redirects={
        BASE_URL + '/start': (307, BASE_URL + '/end'),
    })
    r = _session(adapter).request(b'PUT', BASE_URL + '/start', data='payload')
    assert [p.method for p in adapter.requests] == ['PUT', 'PUT']
    assert r.ok
