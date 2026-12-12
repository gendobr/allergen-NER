"""
Єдина точка входу для нормалізації сутностей, знайдених NER-моделлю
(Фаза 4 дослідницького завдання): span-текст + мітка -> канонічна категорія.

Для ALLERGEN/ADDITIVE повертає структуровану категорію (див. відповідні
модулі). DISCLAIMER/NEGATION не мають канонічної категорії в поточній
схемі (це не entity, а мовний акт/заперечення) — нормалізація для них
навмисно тотожна.
"""

from .additive_db import normalize_additive
from .allergen_categories import CANONICAL_CATEGORIES, normalize_allergen


def normalize_entity(span_text: str, label: str):
    """Повертає dict: {label, category, match_type, ...extra}."""
    if label == "ALLERGEN":
        category, match_type = normalize_allergen(span_text)
        return {"label": label, "category": category, "match_type": match_type}
    if label == "ADDITIVE":
        result = normalize_additive(span_text)
        return {"label": label, **result}
    return {"label": label, "category": None, "match_type": "not_applicable"}


__all__ = ["normalize_entity", "normalize_allergen", "normalize_additive", "CANONICAL_CATEGORIES"]
