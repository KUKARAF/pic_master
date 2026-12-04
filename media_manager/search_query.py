"""Unified search query language (pure, no I/O).

Grammar (whitespace separated terms)::

    @john  @"john smith"      a person (face identity)
    #beach #"new year"        a tag
    category:cars             a category      (category:"old cars")
    set:bogota  set:"bogota trip"   a set
    age=30  age<35  age>=20  age=20-30    estimated face age (also ``age:30``)
    gender=M  gender=F  gender:female     estimated face gender (M/F/male/female)
    anything else             free text -> semantic (SigLIP 2) query

``not`` (a standalone word, any case) or a ``-`` prefix negates the NEXT term:
``not @john park`` -> exclude john, semantic "park"; ``@jenny not set:"bogota trip"``;
``-@john``; ``not car`` / ``-car`` -> negative semantic text. Only the single next term is
negated. A trailing ``not`` with nothing after it is plain free text. Quotes group a value
(``"red car"`` alone is one free-text phrase); an unterminated quote runs to the end.
A bare ``-`` or ``@``/``#``/``key:`` with an empty value is treated as free text.
"""
from dataclasses import dataclass, field
import re
from typing import List

KINDS = ('people', 'tags', 'categories', 'sets')
_AGE_RE = re.compile(r'^age(<=|>=|!=|=|<|>|:)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?$', re.I)
_GENDER_RE = re.compile(r'^gender(=|:|!=)(m|f|male|female)$', re.I)
_PREFIX_KINDS = {'category': 'categories', 'cat': 'categories', 'set': 'sets',
                 'tag': 'tags', 'person': 'people', 'people': 'people'}


@dataclass
class ParsedQuery:
    people_include: List[str] = field(default_factory=list)
    people_exclude: List[str] = field(default_factory=list)
    tags_include: List[str] = field(default_factory=list)
    tags_exclude: List[str] = field(default_factory=list)
    categories_include: List[str] = field(default_factory=list)
    categories_exclude: List[str] = field(default_factory=list)
    sets_include: List[str] = field(default_factory=list)
    sets_exclude: List[str] = field(default_factory=list)
    semantic_positive: str = ''
    semantic_negative: str = ''
    # Face age/gender conditions: age -> [(op, value, negated)], op in < <= > >= = !=;
    # gender -> [('M'|'F', negated)]. A face must satisfy ALL non-negated conditions;
    # a negated condition excludes any photo having a face that satisfies it.
    age_conds: List[tuple] = field(default_factory=list)
    gender_conds: List[tuple] = field(default_factory=list)

    def has_filters(self):
        return bool(self.age_conds or self.gender_conds) or any(
            getattr(self, f'{k}_{s}') for k in KINDS for s in ('include', 'exclude'))

    def is_empty(self):
        return not (self.has_filters() or self.semantic_positive or self.semantic_negative)

    def to_dict(self):
        d = {f'{k}_{s}': list(getattr(self, f'{k}_{s}')) for k in KINDS for s in ('include', 'exclude')}
        d['age_conds'] = [list(c) for c in self.age_conds]
        d['gender_conds'] = [list(c) for c in self.gender_conds]
        d['semantic_positive'] = self.semantic_positive
        d['semantic_negative'] = self.semantic_negative
        return d


def _read_value(s, i):
    """Read a value starting at s[i]: a quoted string (quotes stripped) or a run up to
    whitespace. Returns (value, next_index)."""
    n = len(s)
    if i < n and s[i] == '"':
        j = s.find('"', i + 1)
        if j == -1:
            return s[i + 1:], n
        return s[i + 1:j], j + 1
    j = i
    while j < n and not s[j].isspace():
        j += 1
    return s[i:j], j


def _tokenize(s):
    """[(kind, value, negated_by_dash)]; kind is people/tags/categories/sets/text."""
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i].isspace():
            i += 1
            continue
        neg = False
        if s[i] == '-' and i + 1 < n and not s[i + 1].isspace():
            neg, i = True, i + 1
        kind, value = 'text', None
        if s[i] in '@#':
            val, j = _read_value(s, i + 1)
            if val.strip():
                kind, value, i = ('people' if s[i] == '@' else 'tags'), val.strip(), j
        elif s[i] != '"':
            j = i
            while j < n and not s[j].isspace() and s[j] not in ':"':
                j += 1
            if j < n and s[j] == ':' and s[i:j].lower() in _PREFIX_KINDS:
                val, j2 = _read_value(s, j + 1)
                if val.strip():
                    kind, value, i = _PREFIX_KINDS[s[i:j].lower()], val.strip(), j2
        if value is None:
            value, i = _read_value(s, i)
            value = value.strip()
            if not value:
                continue
            if _AGE_RE.match(value):
                kind = 'age'
            elif _GENDER_RE.match(value):
                kind = 'gender'
        out.append((kind, value, neg))
    return out


def parse_query(text):
    """Parse `text` into a ParsedQuery. Never raises; None/'' -> empty query."""
    pq = ParsedQuery()
    pos, neg_words = [], []
    pending = False
    for kind, value, neg in _tokenize(text or ''):
        if kind == 'text' and not neg and value.lower() == 'not':
            pending = True
            continue
        negated = neg or pending
        pending = False
        if kind == 'age':
            m = _AGE_RE.match(value)
            op, lo, hi = m.group(1), float(m.group(2)), m.group(3)
            op = '=' if op == ':' else op
            if hi is not None:   # age=20-30 -> inclusive range
                if negated:      # not in range == below lo OR above hi; keep as one range cond
                    pq.age_conds.append(('range', (lo, float(hi)), True))
                else:
                    pq.age_conds.append(('>=', lo, False))
                    pq.age_conds.append(('<=', float(hi), False))
            else:
                pq.age_conds.append((op, lo, negated))
        elif kind == 'gender':
            m = _GENDER_RE.match(value)
            g = 'M' if m.group(2).lower().startswith('m') else 'F'
            if m.group(1) == '!=':
                negated = not negated
            pq.gender_conds.append((g, negated))
        elif kind == 'text':
            (neg_words if negated else pos).append(value)
        else:
            getattr(pq, f'{kind}_{"exclude" if negated else "include"}').append(value)
    if pending:
        pos.append('not')   # dangling "not": just a word
    pq.semantic_positive = ' '.join(pos)
    pq.semantic_negative = ' '.join(neg_words)
    return pq
