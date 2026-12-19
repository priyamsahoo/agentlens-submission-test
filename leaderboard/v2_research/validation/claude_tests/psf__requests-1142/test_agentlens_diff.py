import requests


URL = 'http://example.com/path'


def _has_content_length(prepared):
    return any(k.lower() == 'content-length' for k in prepared.headers.keys())


def test_get_without_body_has_no_content_length():
    req = requests.Request('GET', URL).prepare()
    assert not _has_content_length(req)
    assert 'Content-Length' not in req.headers


def test_head_without_body_has_no_content_length():
    req = requests.Request('HEAD', URL).prepare()
    assert not _has_content_length(req)
    assert 'Content-Length' not in req.headers


def test_lowercase_get_method_has_no_content_length():
    req = requests.Request('get', URL).prepare()
    assert req.method == 'GET'
    assert not _has_content_length(req)


def test_get_with_params_has_no_content_length():
    req = requests.Request('GET', URL, params={'q': 'search', 'page': '2'}).prepare()
    assert 'q=search' in req.url
    assert not _has_content_length(req)


def test_get_with_custom_headers_has_no_content_length():
    req = requests.Request('GET', URL, headers={'X-Custom': 'value'}).prepare()
    assert req.headers['X-Custom'] == 'value'
    assert not _has_content_length(req)


def test_get_with_empty_data_has_no_content_length():
    req = requests.Request('GET', URL, data={}).prepare()
    assert not _has_content_length(req)


def test_get_with_body_sets_content_length():
    req = requests.Request('GET', URL, data={'life': '42'}).prepare()
    assert req.body == 'life=42'
    assert req.headers['Content-Length'] == str(len(req.body))


def test_post_without_body_sends_zero_content_length():
    req = requests.Request('POST', URL).prepare()
    assert req.headers['Content-Length'] == '0'


def test_put_without_body_sends_zero_content_length():
    req = requests.Request('PUT', URL).prepare()
    assert req.headers['Content-Length'] == '0'


def test_patch_without_body_sends_zero_content_length():
    req = requests.Request('PATCH', URL).prepare()
    assert req.headers['Content-Length'] == '0'


def test_post_with_form_data_sets_body_length():
    req = requests.Request('POST', URL, data={'a': 'b', 'c': 'd'}).prepare()
    assert req.headers['Content-Length'] == str(len(req.body))


def test_post_with_string_data_sets_body_length():
    req = requests.Request('POST', URL, data='hello world').prepare()
    assert req.headers['Content-Length'] == '11'
