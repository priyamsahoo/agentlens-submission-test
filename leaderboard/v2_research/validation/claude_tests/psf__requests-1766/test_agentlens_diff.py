import hashlib
import io
import re

import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPDigestAuth
from requests.utils import parse_dict_header

try:
    from requests.packages.urllib3.response import HTTPResponse
except ImportError:  # pragma: no cover
    from urllib3.response import HTTPResponse


URL = 'http://digest.example/digest-auth/auth/user/pass'
PATH = '/digest-auth/auth/user/pass'
REALM = 'me@kennethreitz.com'
NONCE = 'dcd98b7102dd2f0e8b11d0f600bfb0c093'


def build_header(chal, method='GET', url=URL, username='user',
                 password='pass', auth=None):
    if auth is None:
        auth = HTTPDigestAuth(username, password)
    auth.chal = dict(chal)
    return auth.build_digest_header(method, url)


def header_fields(header):
    assert header.startswith('Digest ')
    return parse_dict_header(header[len('Digest '):])


def md5_hex(value):
    return hashlib.md5(value.encode('utf-8')).hexdigest()


class FakeDigestServer(HTTPAdapter):
    """Adapter answering with a digest challenge until authorized."""

    def __init__(self, challenge):
        super(FakeDigestServer, self).__init__()
        self.challenge = challenge
        self.sent = []

    def send(self, request, **kwargs):
        self.sent.append(dict(request.headers))
        if 'Authorization' in request.headers:
            status, headers = 200, {}
        else:
            status, headers = 401, {'WWW-Authenticate': self.challenge}
        raw = HTTPResponse(body=io.BytesIO(b''), headers=headers,
                           status=status, preload_content=False)
        return self.build_response(request, raw)


def digest_session(challenge):
    adapter = FakeDigestServer(challenge)
    session = requests.Session()
    session.mount('http://', adapter)
    return session, adapter


def test_qop_value_is_double_quoted():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth'})
    assert 'qop="auth"' in header


def test_qop_value_is_not_sent_unquoted():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth'})
    assert re.search(r'qop=auth\b', header) is None


def test_qop_options_list_results_in_quoted_auth():
    header = build_header(
        {'realm': REALM, 'nonce': NONCE, 'qop': 'auth,auth-int'})
    assert 'qop="auth"' in header
    assert 'auth-int' not in header


def test_challenge_without_qop_omits_qop_directive():
    header = build_header({'realm': REALM, 'nonce': NONCE})
    assert header.startswith('Digest ')
    assert 'qop=' not in header
    assert 'cnonce=' not in header


def test_parsed_header_contains_expected_fields():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth'})
    fields = header_fields(header)
    assert fields['qop'] == 'auth'
    assert fields['username'] == 'user'
    assert fields['realm'] == REALM
    assert fields['nonce'] == NONCE
    assert fields['uri'] == PATH
    assert fields['cnonce']
    assert fields['nc'] == '00000001'


def test_response_digest_follows_rfc2617_with_qop():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth'})
    fields = header_fields(header)
    ha1 = md5_hex('user:%s:pass' % REALM)
    ha2 = md5_hex('GET:%s' % PATH)
    expected = md5_hex('%s:%s:%s:%s:%s:%s' % (
        ha1, NONCE, fields['nc'], fields['cnonce'], 'auth', ha2))
    assert fields['response'] == expected


def test_qop_quoted_alongside_opaque_and_algorithm():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth',
                           'opaque': '5ccc069c403ebaf9f0171e9517f40e41',
                           'algorithm': 'MD5'})
    assert 'qop="auth"' in header
    fields = header_fields(header)
    assert fields['qop'] == 'auth'
    assert fields['opaque'] == '5ccc069c403ebaf9f0171e9517f40e41'


def test_qop_quoted_with_sha_algorithm():
    header = build_header({'realm': REALM, 'nonce': NONCE, 'qop': 'auth',
                           'algorithm': 'SHA'})
    assert 'qop="auth"' in header
    assert re.search(r'qop=auth\b', header) is None


def test_qop_stays_quoted_on_repeated_use_of_nonce():
    auth = HTTPDigestAuth('user', 'pass')
    chal = {'realm': REALM, 'nonce': NONCE, 'qop': 'auth'}
    first = build_header(chal, auth=auth)
    second = build_header(chal, auth=auth)
    assert 'qop="auth"' in first
    assert 'qop="auth"' in second
    assert header_fields(first)['nc'] == '00000001'
    assert header_fields(second)['nc'] == '00000002'


def test_digest_auth_flow_sends_quoted_qop():
    challenge = 'Digest realm="%s", nonce="%s", qop="auth"' % (REALM, NONCE)
    session, adapter = digest_session(challenge)
    r = session.get(URL, auth=HTTPDigestAuth('user', 'pass'))
    assert r.status_code == 200
    assert len(adapter.sent) == 2
    assert 'Authorization' not in adapter.sent[0]
    authorization = adapter.sent[1]['Authorization']
    assert 'qop="auth"' in authorization
    assert '"auth"' in r.request.headers['Authorization']


def test_digest_auth_flow_with_multiple_qop_options():
    challenge = ('Digest realm="%s", nonce="%s", qop="auth,auth-int"'
                 % (REALM, NONCE))
    session, adapter = digest_session(challenge)
    r = session.get(URL, auth=HTTPDigestAuth('user', 'pass'))
    assert r.status_code == 200
    authorization = r.request.headers['Authorization']
    assert 'qop="auth"' in authorization
    assert re.search(r'qop=auth\b', authorization) is None
