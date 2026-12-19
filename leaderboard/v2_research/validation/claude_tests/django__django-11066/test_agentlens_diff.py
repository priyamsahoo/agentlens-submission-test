from django.apps import apps
from django.contrib.contenttypes.management import RenameContentType
from django.contrib.contenttypes.models import ContentType
from django.db import connections
from django.test import TestCase, override_settings

from .models import Article, Author


class WriteToDefaultRouter:
    """Routes every write to 'default', like a dynamic router would."""

    def db_for_write(self, model, **hints):
        return 'default'


class ReadWriteDefaultRouter:
    """Routes every read and write to 'default'."""

    def db_for_read(self, model, **hints):
        return 'default'

    def db_for_write(self, model, **hints):
        return 'default'


class WriteToOtherRouter:
    """Routes every write to 'other'."""

    def db_for_write(self, model, **hints):
        return 'other'


class NoMigrateOnOtherRouter:
    """Writes go to 'default'; migrations are not allowed on 'other'."""

    def db_for_write(self, model, **hints):
        return 'default'

    def allow_migrate(self, db, app_label, **hints):
        return db != 'other'


APP_LABEL = 'contenttypes_tests'


def run_rename(db, old_model, new_model, app_label=APP_LABEL, backward=False):
    operation = RenameContentType(app_label, old_model, new_model)
    schema_editor = connections[db].schema_editor()
    if backward:
        operation.rename_backward(apps, schema_editor)
    else:
        operation.rename_forward(apps, schema_editor)


def ct_exists(db, model, app_label=APP_LABEL):
    return ContentType.objects.using(db).filter(app_label=app_label, model=model).exists()


class RenameContentTypeDatabaseTests(TestCase):
    databases = {'default', 'other'}

    def setUp(self):
        ContentType.objects.clear_cache()
        self.addCleanup(ContentType.objects.clear_cache)

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_rename_forward_saves_on_migrated_database(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertFalse(ct_exists('other', 'foo'))
        self.assertTrue(ct_exists('other', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_rename_backward_saves_on_migrated_database(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='renamedfoo')
        run_rename('other', 'foo', 'renamedfoo', backward=True)
        self.assertTrue(ct_exists('other', 'foo'))
        self.assertFalse(ct_exists('other', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_round_trip_on_other_database(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertTrue(ct_exists('other', 'renamedfoo'))
        run_rename('other', 'foo', 'renamedfoo', backward=True)
        self.assertTrue(ct_exists('other', 'foo'))
        self.assertFalse(ct_exists('other', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_default_database_untouched_when_renaming_on_other(self):
        default_ct = ContentType.objects.using('default').create(app_label=APP_LABEL, model='foo')
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertTrue(ct_exists('default', 'foo'))
        self.assertFalse(ct_exists('default', 'renamedfoo'))
        default_ct.refresh_from_db(using='default')
        self.assertEqual(default_ct.model, 'foo')
        self.assertTrue(ct_exists('other', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[ReadWriteDefaultRouter()])
    def test_rename_on_other_with_read_and_write_routed_to_default(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertFalse(ct_exists('other', 'foo'))
        self.assertTrue(ct_exists('other', 'renamedfoo'))
        self.assertFalse(ct_exists('default', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToOtherRouter()])
    def test_rename_on_default_when_router_writes_to_other(self):
        ContentType.objects.using('default').create(app_label=APP_LABEL, model='foo')
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('default', 'foo', 'renamedfoo')
        self.assertFalse(ct_exists('default', 'foo'))
        self.assertTrue(ct_exists('default', 'renamedfoo'))
        self.assertTrue(ct_exists('other', 'foo'))
        self.assertFalse(ct_exists('other', 'renamedfoo'))

    def test_rename_on_other_without_routers(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertFalse(ct_exists('other', 'foo'))
        self.assertTrue(ct_exists('other', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_missing_content_type_on_other_is_ignored(self):
        ContentType.objects.using('default').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertFalse(ct_exists('other', 'foo'))
        self.assertFalse(ct_exists('other', 'renamedfoo'))
        self.assertTrue(ct_exists('default', 'foo'))
        self.assertFalse(ct_exists('default', 'renamedfoo'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_conflicting_content_type_on_other_is_handled(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='renamedfoo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertTrue(ct_exists('other', 'foo'))
        self.assertTrue(ct_exists('other', 'renamedfoo'))
        self.assertEqual(
            ContentType.objects.using('other').filter(app_label=APP_LABEL, model='renamedfoo').count(), 1
        )

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_real_model_content_type_renamed_only_on_other(self):
        ContentType.objects.db_manager('other').get_for_model(Author)
        ContentType.objects.db_manager('other').get_for_model(Article)
        ContentType.objects.db_manager('default').get_for_model(Author)
        ContentType.objects.clear_cache()
        run_rename('other', 'author', 'writer')
        self.assertFalse(ct_exists('other', 'author'))
        self.assertTrue(ct_exists('other', 'writer'))
        self.assertTrue(ct_exists('other', 'article'))
        self.assertTrue(ct_exists('default', 'author'))
        self.assertFalse(ct_exists('default', 'writer'))

    @override_settings(DATABASE_ROUTERS=[WriteToDefaultRouter()])
    def test_lookup_after_rename_on_other_sees_new_name(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        ct = ContentType.objects.db_manager('other').get_by_natural_key(APP_LABEL, 'renamedfoo')
        self.assertEqual(ct.model, 'renamedfoo')
        with self.assertRaises(ContentType.DoesNotExist):
            ContentType.objects.db_manager('other').get_by_natural_key(APP_LABEL, 'foo')

    @override_settings(DATABASE_ROUTERS=[NoMigrateOnOtherRouter()])
    def test_no_rename_when_migrate_not_allowed_on_other(self):
        ContentType.objects.using('other').create(app_label=APP_LABEL, model='foo')
        run_rename('other', 'foo', 'renamedfoo')
        self.assertTrue(ct_exists('other', 'foo'))
        self.assertFalse(ct_exists('other', 'renamedfoo'))
        self.assertFalse(ct_exists('default', 'renamedfoo'))
