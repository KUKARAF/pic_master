"""Unit tests for media_manager.search_query (pure parser)."""
from media_manager.search_query import parse_query


def test_empty():
    for t in ('', '   ', None):
        assert parse_query(t).is_empty()


def test_plain_free_text():
    q = parse_query('red  car at night')
    assert q.semantic_positive == 'red car at night'
    assert not q.has_filters() and q.semantic_negative == ''


def test_each_kind():
    q = parse_query('@john #beach category:cars set:bogota')
    assert q.people_include == ['john'] and q.tags_include == ['beach']
    assert q.categories_include == ['cars'] and q.sets_include == ['bogota']
    assert q.semantic_positive == ''


def test_quoted_values():
    q = parse_query('set:"bogota trip" @"john smith" #"new year" category:"old cars" "red car"')
    assert q.sets_include == ['bogota trip'] and q.people_include == ['john smith']
    assert q.tags_include == ['new year'] and q.categories_include == ['old cars']
    assert q.semantic_positive == 'red car'


def test_not_applies_to_next_term_only():
    q = parse_query('not @john park')
    assert q.people_exclude == ['john'] and q.people_include == []
    assert q.semantic_positive == 'park'


def test_not_with_quoted_set():
    q = parse_query('@jenny not set:"bogota trip"')
    assert q.people_include == ['jenny'] and q.sets_exclude == ['bogota trip']
    assert q.sets_include == []


def test_dash_prefix():
    q = parse_query('-@john -#beach -set:x -category:y')
    assert q.people_exclude == ['john'] and q.tags_exclude == ['beach']
    assert q.sets_exclude == ['x'] and q.categories_exclude == ['y']


def test_negative_semantic():
    assert parse_query('dog not car').semantic_negative == 'car'
    assert parse_query('dog -car').semantic_negative == 'car'
    q = parse_query('not red car')
    assert q.semantic_negative == 'red' and q.semantic_positive == 'car'
    q = parse_query('not "red car"')
    assert q.semantic_negative == 'red car' and q.semantic_positive == ''


def test_not_is_case_insensitive_and_dangling():
    assert parse_query('NOT @a').people_exclude == ['a']
    assert parse_query('park not').semantic_positive == 'park not'
    assert parse_query('not').semantic_positive == 'not'


def test_dash_inside_words_and_lone_dash():
    q = parse_query('well-known - x-ray')
    assert q.semantic_positive == 'well-known - x-ray'
    assert q.semantic_negative == ''


def test_empty_values_are_free_text():
    q = parse_query('@ # set:')
    assert not q.has_filters()
    assert q.semantic_positive


def test_unterminated_quote():
    assert parse_query('set:"bogota trip').sets_include == ['bogota trip']


def test_unknown_prefix_is_text():
    assert parse_query('foo:bar').semantic_positive == 'foo:bar'


def test_multiple_and_mixed():
    q = parse_query('@a @b not @c #x #y -set:s sunny beach not rain')
    assert q.people_include == ['a', 'b'] and q.people_exclude == ['c']
    assert q.tags_include == ['x', 'y'] and q.sets_exclude == ['s']
    assert q.semantic_positive == 'sunny beach' and q.semantic_negative == 'rain'


def test_to_dict_keys():
    d = parse_query('@a').to_dict()
    assert d['people_include'] == ['a'] and 'semantic_negative' in d and 'sets_exclude' in d


def test_age_and_gender_terms():
    q = parse_query('age=30 age<35 gender=M park')
    assert q.age_conds == [('=', 30.0, False), ('<', 35.0, False)]
    assert q.gender_conds == [('M', False)]
    assert q.semantic_positive == 'park' and q.has_filters()
    q = parse_query('age>=20 gender:female -gender=M not age<18 age=20-30')
    assert ('>=', 20.0, False) in q.age_conds and ('<', 18.0, True) in q.age_conds
    assert q.gender_conds == [('F', False), ('M', True)]
    assert ('>=', 20.0, False) in q.age_conds and ('<=', 30.0, False) in q.age_conds
    assert parse_query('age=old').semantic_positive == 'age=old'

