import os
import shutil
import stat
import sys
import tempfile
import unittest

from django.conf import global_settings, settings
from django.core.files.base import ContentFile
from django.core.files.storage import FileSystemStorage, default_storage
from django.core.files.uploadedfile import (
    SimpleUploadedFile, TemporaryUploadedFile,
)
from django.test import TestCase, override_settings

posix_only = unittest.skipIf(
    sys.platform == 'win32', 'File permission modes are POSIX-specific.'
)


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def make_temporary_upload(name='large.txt', content=b'x' * 4096):
    upload = TemporaryUploadedFile(name, 'text/plain', len(content), 'utf-8')
    upload.write(content)
    upload.seek(0)
    return upload


class DefaultFileUploadPermissionsTests(TestCase):

    def test_global_default_is_0o644(self):
        self.assertEqual(global_settings.FILE_UPLOAD_PERMISSIONS, 0o644)

    def test_active_settings_default_is_0o644(self):
        self.assertEqual(settings.FILE_UPLOAD_PERMISSIONS, 0o644)

    def test_default_storage_uses_0o644(self):
        self.assertEqual(default_storage.file_permissions_mode, 0o644)

    def test_new_filesystem_storage_uses_0o644(self):
        storage = FileSystemStorage(location=tempfile.gettempdir())
        self.assertEqual(storage.file_permissions_mode, 0o644)

    def test_explicit_storage_argument_overrides_default(self):
        storage = FileSystemStorage(
            location=tempfile.gettempdir(), file_permissions_mode=0o600,
        )
        self.assertEqual(storage.file_permissions_mode, 0o600)

    def test_setting_can_still_be_overridden_to_none(self):
        with self.settings(FILE_UPLOAD_PERMISSIONS=None):
            storage = FileSystemStorage(location=tempfile.gettempdir())
            self.assertIsNone(storage.file_permissions_mode)


@posix_only
class SavedFilePermissionsTests(TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self.storage = FileSystemStorage(location=self.tmpdir)

    def save_memory_upload(self, storage=None):
        storage = storage or self.storage
        upload = SimpleUploadedFile('small.txt', b'small content')
        name = storage.save('small.txt', upload)
        return storage.path(name)

    def save_temporary_upload(self, storage=None):
        storage = storage or self.storage
        upload = make_temporary_upload()
        self.addCleanup(upload.close)
        name = storage.save('large.txt', upload)
        return storage.path(name)

    def test_saved_content_file_gets_0o644(self):
        name = self.storage.save('content.txt', ContentFile(b'data'))
        self.assertEqual(file_mode(self.storage.path(name)), 0o644)

    def test_saved_in_memory_upload_gets_0o644(self):
        self.assertEqual(file_mode(self.save_memory_upload()), 0o644)

    def test_saved_temporary_upload_gets_0o644(self):
        self.assertEqual(file_mode(self.save_temporary_upload()), 0o644)

    def test_memory_and_temporary_uploads_have_consistent_permissions(self):
        small = self.save_memory_upload()
        large = self.save_temporary_upload()
        self.assertEqual(file_mode(small), file_mode(large))

    def test_default_permissions_do_not_depend_on_umask(self):
        old_umask = os.umask(0o077)
        try:
            small = self.save_memory_upload()
            large = self.save_temporary_upload()
        finally:
            os.umask(old_umask)
        self.assertEqual(file_mode(small), 0o644)
        self.assertEqual(file_mode(large), 0o644)

    def test_overridden_setting_is_applied_to_saved_files(self):
        with self.settings(FILE_UPLOAD_PERMISSIONS=0o640):
            storage = FileSystemStorage(location=self.tmpdir)
            small = self.save_memory_upload(storage)
            large = self.save_temporary_upload(storage)
        self.assertEqual(file_mode(small), 0o640)
        self.assertEqual(file_mode(large), 0o640)

    def test_storage_using_media_root_gets_0o644(self):
        with override_settings(MEDIA_ROOT=self.tmpdir):
            storage = FileSystemStorage()
            name = storage.save('media.txt', ContentFile(b'media'))
            path = storage.path(name)
        self.assertEqual(file_mode(path), 0o644)
