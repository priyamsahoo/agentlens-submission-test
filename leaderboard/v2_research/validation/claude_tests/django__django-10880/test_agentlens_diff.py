import datetime
from decimal import Decimal

from django.db import connection
from django.db.models import Count, FloatField, IntegerField, Q, Value
from django.db.models.expressions import Case, When
from django.test import TestCase
from django.test.utils import CaptureQueriesContext

from .models import Author, Book, Publisher


class CountDistinctConditionalTests(TestCase):

    @classmethod
    def setUpTestData(cls):
        cls.a1 = Author.objects.create(name='Ann', age=30)
        cls.a2 = Author.objects.create(name='Bob', age=40)
        cls.a3 = Author.objects.create(name='Cid', age=50)
        cls.p1 = Publisher.objects.create(name='Pub One', num_awards=3)
        cls.p2 = Publisher.objects.create(name='Pub Two', num_awards=1)

        def make_book(isbn, pages, rating, publisher, contact):
            return Book.objects.create(
                isbn=isbn,
                name='Book %s' % isbn,
                pages=pages,
                rating=rating,
                price=Decimal('10.00'),
                contact=contact,
                publisher=publisher,
                pubdate=datetime.date(2010, 1, 1),
            )

        # pages > 300: b2 (4.0, p1), b3 (4.0, p2), b4 (4.0, p2), b5 (5.0, p1)
        cls.b1 = make_book('000000001', 100, 3.0, cls.p1, cls.a1)
        cls.b2 = make_book('000000002', 400, 4.0, cls.p1, cls.a1)
        cls.b3 = make_book('000000003', 500, 4.0, cls.p2, cls.a2)
        cls.b4 = make_book('000000004', 350, 4.0, cls.p2, cls.a3)
        cls.b5 = make_book('000000005', 600, 5.0, cls.p1, cls.a2)

    def test_count_distinct_case_when_aggregate(self):
        aggs = Book.objects.aggregate(
            n=Count(Case(When(pages__gt=300, then='rating')), distinct=True),
        )
        self.assertEqual(aggs['n'], 2)

    def test_count_non_distinct_case_when_aggregate(self):
        aggs = Book.objects.aggregate(
            n=Count(Case(When(pages__gt=300, then='rating'))),
        )
        self.assertEqual(aggs['n'], 4)

    def test_count_distinct_with_filter(self):
        aggs = Book.objects.aggregate(
            n=Count('rating', filter=Q(pages__gt=300), distinct=True),
        )
        self.assertEqual(aggs['n'], 2)

    def test_count_distinct_with_filter_matching_nothing(self):
        aggs = Book.objects.aggregate(
            n=Count('rating', filter=Q(pages__gt=10000), distinct=True),
        )
        self.assertEqual(aggs['n'], 0)

    def test_count_distinct_case_with_value_result(self):
        aggs = Book.objects.aggregate(
            n=Count(
                Case(When(pages__gt=300, then=Value(1, output_field=IntegerField()))),
                distinct=True,
            ),
        )
        self.assertEqual(aggs['n'], 1)

    def test_count_distinct_case_multiple_whens(self):
        aggs = Book.objects.aggregate(
            n=Count(
                Case(
                    When(pages__lt=200, then='contact'),
                    When(pages__gt=550, then='contact'),
                ),
                distinct=True,
            ),
        )
        # b1 -> a1, b5 -> a2
        self.assertEqual(aggs['n'], 2)

    def test_count_distinct_case_with_default(self):
        aggs = Book.objects.aggregate(
            n=Count(
                Case(
                    When(pages__gt=300, then='rating'),
                    default=Value(-1.0, output_field=FloatField()),
                    output_field=FloatField(),
                ),
                distinct=True,
            ),
        )
        # {4.0, 5.0, -1.0}
        self.assertEqual(aggs['n'], 3)

    def test_count_distinct_case_annotation_per_group(self):
        qs = Publisher.objects.annotate(
            n=Count(Case(When(book__pages__gt=300, then='book__rating')), distinct=True),
        ).order_by('name')
        self.assertEqual(
            list(qs.values_list('name', 'n')),
            [('Pub One', 2), ('Pub Two', 1)],
        )

    def test_count_distinct_case_combined_with_filter(self):
        aggs = Book.objects.aggregate(
            n=Count(
                Case(When(pages__gt=300, then='rating')),
                distinct=True,
                filter=Q(publisher=self.p2),
            ),
        )
        self.assertEqual(aggs['n'], 1)

    def test_count_distinct_plain_field_still_works(self):
        aggs = Book.objects.aggregate(n=Count('contact', distinct=True))
        self.assertEqual(aggs['n'], 3)

    def test_count_distinct_case_sql_has_separator(self):
        with CaptureQueriesContext(connection) as ctx:
            Book.objects.aggregate(
                n=Count(Case(When(pages__gt=300, then='rating')), distinct=True),
            )
        sql = ctx.captured_queries[-1]['sql']
        self.assertNotIn('DISTINCTCASE', sql.upper())

    def test_count_distinct_and_non_distinct_together(self):
        aggs = Book.objects.aggregate(
            distinct_n=Count(Case(When(pages__gt=300, then='rating')), distinct=True),
            total_n=Count(Case(When(pages__gt=300, then='rating'))),
        )
        self.assertEqual(aggs, {'distinct_n': 2, 'total_n': 4})
