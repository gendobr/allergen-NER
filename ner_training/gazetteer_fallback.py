"""
Доповнення ALLERGEN-спанів газетиром (постобробка після моделі).

Якщо термін з ALLERGEN_TERMS є в тексті, а модель не передбачила нічого
поверх нього, додаємо ALLERGEN-спан. Це знімає пропуски на словах, які
модель не бачила в навчальних текстах (див. docs/REPORT.md, term probe).

Збіг, що перетинається з будь-якою вже передбаченою сутністю (зокрема
NEGATION або ADDITIVE), не додається: так `gluten-free` не стає алергеном,
а `soy lecithin` не дає зайвого ALLERGEN на `soy`. Пошук ідентичний
регексу з annotate_openfoodfacts.py (ціле слово, необов'язкове `s`), термін
довший має пріоритет.

Usage (з safety_eval.py: --gazetteer-fallback):
    from ner_training.gazetteer_fallback import add_gazetteer_spans
"""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from annotate_openfoodfacts import ALLERGEN_TERMS  # noqa: E402

_TERMS = sorted({t.lower() for terms in ALLERGEN_TERMS.values() for t in terms}, key=len, reverse=True)
_PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in _TERMS) + r")s?\b", re.IGNORECASE)


def add_gazetteer_spans(doc):
    taken = [(e.start_char, e.end_char) for e in doc.ents]
    added = []
    for m in _PATTERN.finditer(doc.text):
        s, e = m.span()
        if any(s < te and e > ts for ts, te in taken):
            continue
        span = doc.char_span(s, e, label="ALLERGEN", alignment_mode="expand")
        if span is None:
            continue
        if any(span.start < x.end and span.end > x.start for x in list(doc.ents) + added):
            continue
        taken.append((s, e))
        added.append(span)
    if added:
        doc.ents = sorted(list(doc.ents) + added, key=lambda x: x.start)
    return doc
