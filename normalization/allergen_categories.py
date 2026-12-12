"""
Нормалізація ALLERGEN-спанів у 14 канонічних категорій Annex II
Regulation (EU) No 1169/2011.

Перевикористовує той самий газетир (ALLERGEN_TERMS), яким були згенеровані
силует-мітки в annotate_openfoodfacts.py: тому для ЕТАЛОННОГО спану (точно
такого, як його знайшов gazetteer) нормалізація за побудовою повертає
category exact-match. Це навмисно — інакше не було б стабільної точки
відліку для "gold category" при оцінці (evaluate_normalization.py).
Нетривіальний випадок — це нормалізація СПАНУ, ЗНАЙДЕНОГО МОДЕЛЛЮ: його
межі/форма можуть не збігатися символ-в-символ із газетирним терміном
(відмінювання, урізаний край спану, інший регістр/дефіс тощо), і саме тоді
в хід ідуть tier 2 (підрядок) і tier 3 (fuzzy) нижче.
"""

import difflib
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from annotate_openfoodfacts import ALLERGEN_TERMS  # noqa: E402

CANONICAL_CATEGORIES = sorted(ALLERGEN_TERMS.keys())

# term (lowercase) -> category; довші терміни важливіші при tier-2 підрядковому
# пошуку, тож окремо тримаємо відсортований за довжиною спадно список.
TERM_TO_CATEGORY = {}
for _category, _terms in ALLERGEN_TERMS.items():
    for _term in _terms:
        TERM_TO_CATEGORY[_term.lower()] = _category

ALL_TERMS_BY_LENGTH_DESC = sorted(
    TERM_TO_CATEGORY.keys(), key=len, reverse=True
)

FUZZY_CUTOFF = 0.84


def _strip_plural(s: str) -> str:
    return s[:-1] if s.endswith("s") and s[:-1] in TERM_TO_CATEGORY else s


def normalize_allergen(span_text: str):
    """
    Повертає (category | None, match_type).

    match_type: "exact" | "substring" | "fuzzy" | "unmatched"
    """
    norm = re.sub(r"\s+", " ", span_text.strip().lower())
    norm = norm.strip(".,;:()[]\"'")

    # tier 1: точний збіг (з урахуванням "s?" як у самому gazetteer-регексі)
    if norm in TERM_TO_CATEGORY:
        return TERM_TO_CATEGORY[norm], "exact"
    stripped = _strip_plural(norm)
    if stripped in TERM_TO_CATEGORY:
        return TERM_TO_CATEGORY[stripped], "exact"

    # tier 2: найдовший термін-gazetteer, що входить у спан як ціле слово
    for term in ALL_TERMS_BY_LENGTH_DESC:
        if re.search(r"\b" + re.escape(term) + r"s?\b", norm):
            return TERM_TO_CATEGORY[term], "substring"

    # tier 3: fuzzy — рятує відмінювання/OCR-шум/незначні варіації написання
    match = difflib.get_close_matches(
        norm, TERM_TO_CATEGORY.keys(), n=1, cutoff=FUZZY_CUTOFF
    )
    if match:
        return TERM_TO_CATEGORY[match[0]], "fuzzy"

    return None, "unmatched"
