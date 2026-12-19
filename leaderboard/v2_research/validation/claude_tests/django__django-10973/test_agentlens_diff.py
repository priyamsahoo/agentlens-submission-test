import os
import signal
import subprocess
from unittest import mock

from django.db.backends.postgresql.client import DatabaseClient
from django.test import TestCase


class _RunCapture:
    """Helper that replaces subprocess.run and records what it was given."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        cmd = list(args[0]) if args else list(kwargs.get('args', []))
        env = kwargs.get('env')
        if env is None:
            # Without an explicit env, the child inherits os.environ.
            env = dict(os.environ)
        else:
            env = dict(env)
        self.calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0)

    @property
    def args(self):
        return self.calls[-1][0]

    @property
    def env(self):
        return self.calls[-1][1]


def _clean_environ():
    env = dict(os.environ)
    env.pop('PGPASSWORD', None)
    env.pop('PGPASSFILE', None)
    return env


class PostgreSqlClientPasswordTests(TestCase):

    def _run(self, dbinfo):
        capture = _RunCapture()
        with mock.patch('subprocess.run', new=capture):
            DatabaseClient.runshell_db(dbinfo)
        self.assertEqual(len(capture.calls), 1)
        return capture

    def test_password_passed_in_pgpassword(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': 'somepassword',
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(
            capture.args,
            ['psql', '-U', 'someuser', '-h', 'somehost', '-p', '444', 'dbname'],
        )
        self.assertEqual(capture.env.get('PGPASSWORD'), 'somepassword')

    def test_no_password_does_not_set_pgpassword(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(
            capture.args,
            ['psql', '-U', 'someuser', '-h', 'somehost', '-p', '444', 'dbname'],
        )
        self.assertIsNone(capture.env.get('PGPASSWORD'))

    def test_password_with_colons_is_passed_verbatim(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'some:user',
                'password': 'some:password',
                'host': '::1',
                'port': '444',
            })
        self.assertEqual(
            capture.args,
            ['psql', '-U', 'some:user', '-h', '::1', '-p', '444', 'dbname'],
        )
        self.assertEqual(capture.env.get('PGPASSWORD'), 'some:password')

    def test_password_with_backslashes_is_passed_verbatim(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'some\\user',
                'password': 'some\\password',
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(
            capture.args,
            ['psql', '-U', 'some\\user', '-h', 'somehost', '-p', '444', 'dbname'],
        )
        self.assertEqual(capture.env.get('PGPASSWORD'), 'some\\password')

    def test_non_ascii_password(self):
        username = 'rôle'
        password = 'sésame'
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': username,
                'password': password,
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(
            capture.args,
            ['psql', '-U', username, '-h', 'somehost', '-p', '444', 'dbname'],
        )
        self.assertEqual(capture.env.get('PGPASSWORD'), password)

    def test_password_with_spaces_and_symbols(self):
        password = ' p@ss w0rd!#$%^&*() '
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': password,
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(capture.env.get('PGPASSWORD'), password)

    def test_password_not_on_command_line(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': 'secretvalue',
                'host': 'somehost',
                'port': '444',
            })
        for arg in capture.args:
            self.assertNotIn('secretvalue', arg)


class PostgreSqlClientEnvironmentTests(TestCase):

    def _run(self, dbinfo):
        capture = _RunCapture()
        with mock.patch('subprocess.run', new=capture):
            DatabaseClient.runshell_db(dbinfo)
        self.assertEqual(len(capture.calls), 1)
        return capture

    def test_parent_environment_not_modified(self):
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            before = dict(os.environ)
            self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': 'somepassword',
                'host': 'somehost',
                'port': '444',
            })
            after = dict(os.environ)
        self.assertEqual(before, after)
        self.assertNotIn('PGPASSWORD', after)
        self.assertNotIn('PGPASSFILE', after)

    def test_other_environment_variables_are_inherited(self):
        env = _clean_environ()
        env['AGENTLENS_TEST_MARKER'] = 'marker-value'
        with mock.patch.dict(os.environ, env, clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': 'somepassword',
                'host': 'somehost',
                'port': '444',
            })
        self.assertEqual(capture.env.get('AGENTLENS_TEST_MARKER'), 'marker-value')
        self.assertEqual(capture.env.get('PGPASSWORD'), 'somepassword')

    def test_configured_password_overrides_existing_pgpassword(self):
        env = _clean_environ()
        env['PGPASSWORD'] = 'oldpassword'
        with mock.patch.dict(os.environ, env, clear=True):
            capture = self._run({
                'database': 'dbname',
                'user': 'someuser',
                'password': 'newpassword',
                'host': 'somehost',
                'port': '444',
            })
            self.assertEqual(os.environ['PGPASSWORD'], 'oldpassword')
        self.assertEqual(capture.env.get('PGPASSWORD'), 'newpassword')

    def test_runshell_uses_connection_params(self):
        connection = mock.Mock()
        connection.get_connection_params.return_value = {
            'database': 'dbname',
            'user': 'someuser',
            'password': 'somepassword',
            'host': 'somehost',
            'port': '444',
        }
        capture = _RunCapture()
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            with mock.patch('subprocess.run', new=capture):
                DatabaseClient(connection).runshell()
        self.assertEqual(len(capture.calls), 1)
        self.assertEqual(
            capture.args,
            ['psql', '-U', 'someuser', '-h', 'somehost', '-p', '444', 'dbname'],
        )
        self.assertEqual(capture.env.get('PGPASSWORD'), 'somepassword')

    def test_sigint_handler_restored_after_failure(self):
        def _failing_run(*args, **kwargs):
            self.assertEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
            raise subprocess.CalledProcessError(1, list(args[0]) if args else [])

        sigint_handler = signal.getsignal(signal.SIGINT)
        self.assertNotEqual(sigint_handler, signal.SIG_IGN)
        with mock.patch.dict(os.environ, _clean_environ(), clear=True):
            with mock.patch('subprocess.run', new=_failing_run):
                with self.assertRaises(subprocess.CalledProcessError):
                    DatabaseClient.runshell_db({
                        'database': 'dbname',
                        'password': 'somepassword',
                    })
            self.assertNotIn('PGPASSWORD', os.environ)
        self.assertEqual(sigint_handler, signal.getsignal(signal.SIGINT))
