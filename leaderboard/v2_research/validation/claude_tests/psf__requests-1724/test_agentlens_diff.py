# -*- coding: utf-8 -*-
import io

import pytest

import requests
from requests.adapters import BaseAdapter, HTTPAdapter
from requests.models import Response


URL = 'http://example.invalid/post'
# ``str`` is the native string type on both Python 2 (bytes) and Python 3.
NATIVE_STR = str


def _fake_response(request):
    resp = Response()
    resp.status_code = 200
    resp.raw = io.BytesIO(b'')
    resp.url = request.url
    resp.request = request
    return resp


class RecordingAdapter(BaseAdapter):
    def __init__(self):
        super(RecordingAdapter, self).__init__()
        self.sent = []

    def send(self, request, **kwargs):
        self.sent.append(request)
        return _fake_response(request)

    def close(self):
        pass


def _session_with_adapter():
    s = requests.Session()
    adapter = RecordingAdapter()
    s.mount('http://', adapter)
    return s, adapter


def _binary_files():
    return {u'file': (u'data.bin', io.BytesIO(b'\xcf\x80\xff\x00binary'))}


def test_unicode_method_with_files_succeeds():
    s, adapter = _session_with_adapter()
    r = s.request(method=u'POST', url=URL, files=_binary_files())
    assert r.status_code == 200
    assert len(adapter.sent) == 1


def test_unicode_method_is_native_str_on_prepared_request():
    s, adapter = _session_with_adapter()
    s.request(method=u'POST', url=URL, files=_binary_files())
    prep = adapter.sent[0]
    assert isinstance(prep.method, NATIVE_STR)
    assert prep.method == 'POST'


def test_unicode_method_is_uppercased():
    s, adapter = _session_with_adapter()
    s.request(method=u'post', url=URL)
    assert adapter.sent[0].method == 'POST'
    assert isinstance(adapter.sent[0].method, NATIVE_STR)


def test_mixed_case_unicode_method_is_uppercased():
    s, adapter = _session_with_adapter()
    s.request(method=u'PoSt', url=URL, data={'a': 'b'})
    assert adapter.sent[0].method == 'POST'


@pytest.mark.parametrize('method', [u'GET', u'PUT', u'PATCH', u'DELETE',
                                    u'OPTIONS', u'HEAD'])
def test_other_unicode_methods_become_native_str(method):
    s, adapter = _session_with_adapter()
    r = s.request(method=method, url=URL)
    assert r.status_code == 200
    prep = adapter.sent[0]
    assert prep.method == method.upper()
    assert isinstance(prep.method, NATIVE_STR)


def test_native_str_method_still_works():
    s, adapter = _session_with_adapter()
    r = s.request(method='POST', url=URL, files=_binary_files())
    assert r.status_code == 200
    assert adapter.sent[0].method == 'POST'
    assert isinstance(adapter.sent[0].method, NATIVE_STR)


def test_unicode_method_multipart_body_is_bytes_with_binary_content():
    s, adapter = _session_with_adapter()
    s.request(method=u'POST', url=URL, files=_binary_files())
    prep = adapter.sent[0]
    assert isinstance(prep.body, bytes)
    assert b'\xcf\x80\xff\x00binary' in prep.body
    assert prep.headers['Content-Type'].startswith('multipart/form-data')


def test_unicode_method_start_line_is_ascii_encodable():
    s, adapter = _session_with_adapter()
    s.request(method=u'POST', url=URL, files=_binary_files())
    prep = adapter.sent[0]
    start_line = prep.method + ' /post HTTP/1.1\r\n'
    assert isinstance(start_line, NATIVE_STR)
    start_line.encode('ascii')


def test_api_request_with_unicode_method(monkeypatch):
    sent = []

    def fake_send(self, request, **kwargs):
        sent.append(request)
        return _fake_response(request)

    monkeypatch.setattr(HTTPAdapter, 'send', fake_send)
    r = requests.request(method=u'POST', url=URL, files=_binary_files())
    assert r.status_code == 200
    assert sent[0].method == 'POST'
    assert isinstance(sent[0].method, NATIVE_STR)


def test_unicode_method_with_unicode_field_names_and_data():
    s, adapter = _session_with_adapter()
    s.request(method=u'POST', url=URL,
              data={u'stuff': u'élan'.encode('utf-8')},
              files=_binary_files())
    prep = adapter.sent[0]
    assert prep.method == 'POST'
    assert isinstance(prep.body, bytes)
    assert b'name="stuff"' in prep.body
    assert b'name="file"' in prep.body


def test_unicode_method_form_data_body():
    s, adapter = _session_with_adapter()
    r = s.request(method=u'post', url=URL, data={'key': 'value'})
    assert r.status_code == 200
    prep = adapter.sent[0]
    assert prep.method == 'POST'
    assert 'key=value' in (prep.body if isinstance(prep.body, str)
                           else prep.body.decode('ascii'))
