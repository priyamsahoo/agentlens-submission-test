import pytest

import requests
from requests.exceptions import InvalidURL, RequestException


def test_get_leading_dot_host_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.get('http://.example.com')


def test_prepare_leading_dot_host_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.Request('GET', 'http://.example.com').prepare()


def test_session_prepare_request_leading_dot_raises_invalid_url():
    s = requests.Session()
    try:
        with pytest.raises(InvalidURL):
            s.prepare_request(requests.Request('GET', 'http://.example.com'))
    finally:
        s.close()


def test_leading_dot_error_is_not_unicode_error():
    with pytest.raises(InvalidURL) as excinfo:
        requests.Request('GET', 'http://.example.com').prepare()
    assert not isinstance(excinfo.value, UnicodeError)


def test_leading_dot_error_is_request_exception():
    with pytest.raises(RequestException):
        requests.Request('GET', 'http://.example.com').prepare()


def test_https_leading_dot_host_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.Request('GET', 'https://.example.com').prepare()


def test_leading_dot_with_port_and_path_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.Request('GET', 'http://.example.com:8080/some/path?x=1').prepare()


def test_multiple_leading_dots_raise_invalid_url():
    with pytest.raises(InvalidURL):
        requests.Request('GET', 'http://..example.com').prepare()


def test_post_leading_dot_host_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.post('http://.example.com', data={'a': 'b'})


def test_leading_wildcard_host_raises_invalid_url():
    with pytest.raises(InvalidURL):
        requests.Request('GET', 'http://*example.com').prepare()


def test_valid_hosts_still_prepare():
    for url, expected in [
        ('http://example.com', 'http://example.com/'),
        ('http://sub.example.com/path', 'http://sub.example.com/path'),
        ('https://example.com:8443/a', 'https://example.com:8443/a'),
    ]:
        p = requests.Request('GET', url).prepare()
        assert p.url == expected


def test_trailing_dot_host_still_prepares():
    p = requests.Request('GET', 'http://example.com./').prepare()
    assert p.url == 'http://example.com./'
