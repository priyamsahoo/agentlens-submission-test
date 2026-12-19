# -*- coding: utf-8 -*-
import requests


URL = 'http://example.com'


def _as_bytes(body):
    if isinstance(body, bytes):
        return body
    return body.encode('ascii')


def test_binary_put_body_is_bytes():
    request = requests.Request('PUT', URL,
                               data=u"ööö".encode("utf-8")).prepare()
    assert isinstance(request.body, bytes)


def test_binary_put_body_is_unchanged():
    payload = u"ööö".encode("utf-8")
    request = requests.Request('PUT', URL, data=payload).prepare()
    assert request.body == payload


def test_binary_post_body_is_unchanged():
    payload = u"привет мир".encode("utf-8")
    request = requests.Request('POST', URL, data=payload).prepare()
    assert isinstance(request.body, bytes)
    assert request.body == payload


def test_binary_body_content_length():
    payload = u"ööö".encode("utf-8")
    request = requests.Request('PUT', URL, data=payload).prepare()
    assert request.headers['Content-Length'] == str(len(payload))


def test_arbitrary_non_utf8_bytes_body():
    payload = bytes(bytearray(range(256)))
    request = requests.Request('PUT', URL, data=payload).prepare()
    assert request.body == payload


def test_latin1_encoded_bytes_body():
    payload = u"ööö".encode("latin-1")
    request = requests.Request('POST', URL, data=payload).prepare()
    assert request.body == payload


def test_ascii_bytes_body_content_preserved():
    request = requests.Request('POST', URL, data=b'foo=bar').prepare()
    assert _as_bytes(request.body) == b'foo=bar'


def test_bytes_params_still_encoded_into_url():
    request = requests.Request('GET', URL, params=b'test=foo').prepare()
    assert request.url == 'http://example.com/?test=foo'


def test_str_params_still_encoded_into_url():
    request = requests.Request('GET', URL, params='test=foo').prepare()
    assert request.url == 'http://example.com/?test=foo'


def test_session_prepare_request_binary_body():
    payload = u"ööö".encode("utf-8")
    session = requests.Session()
    prepared = session.prepare_request(
        requests.Request('PUT', URL, data=payload))
    assert prepared.body == payload


def test_binary_body_with_dict_params():
    payload = u"ööö".encode("utf-8")
    request = requests.Request('PUT', URL, data=payload,
                               params={'a': 'b'}).prepare()
    assert request.url == 'http://example.com/?a=b'
    assert request.body == payload


def test_prepared_request_prepare_with_binary_data():
    payload = u"äöü".encode("utf-8")
    prepared = requests.PreparedRequest()
    prepared.prepare(method='PUT', url=URL, data=payload)
    assert isinstance(prepared.body, bytes)
    assert prepared.body == payload
