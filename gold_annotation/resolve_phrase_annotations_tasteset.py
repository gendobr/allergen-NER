"""
Перетворює фразові відповіді C/D (blind_annotations_{C,D}_tasteset_phrase.json,
формат {"entities": [{"phrase": ..., "label": ...}, ...]}) на звичний формат
[[start, end, "LABEL"], ...] -- офсети обчислюються тут, детерміновано, а не
LLM-ом (див. build_blind_prompt_tasteset_phrase.py для причини).

Пошук офсету для кожної фрази -- ПОСЛІДОВНИЙ: курсор `cursor` починається з 0
і після кожного знайденого співпадіння пересувається на його кінець. Це
коректно розв'язує повторювані фрази (той самий інгредієнт двічі в тексті),
ЯКЩО анотатор дотримався інструкції повертати `entities` у порядку появи в
тексті. Якщо фраза не знайдена від `cursor` до кінця тексту -- пробуємо ще
раз від початку тексту (на випадок, якщо анотатор порушив порядок); якщо і
це не вдається -- запис відкидається і фіксується в report (не вгадується).

Після резолюції -- та сама валідація, що й у clean_blind_annotations_tasteset.py
(лейбл у дозволеному наборі, без само-перетинів); тут вона по суті
формальність, бо офсети обчислені з коректного пошуку підрядка, але лишена
для симетрії й на випадок дубльованих non-overlapping-invalid результатів.

Usage:
    python resolve_phrase_annotations_tasteset.py
"""

import json
import os

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}

with open(os.path.join(GOLD_DIR, "blind_sample_texts_tasteset.json"), encoding="utf-8") as fh:
    EXPECTED_TEXTS = json.load(fh)


def resolve_record(i, text, entities, report):
    cursor = 0
    seen = []
    kept = []
    for ent in entities:
        phrase = ent["phrase"]
        lbl = ent["label"]
        if lbl not in LABELS:
            report.append(f"[{i}] dropped phrase {phrase!r}: bad label {lbl!r}")
            continue
        if not phrase:
            report.append(f"[{i}] dropped empty phrase")
            continue
        pos = text.find(phrase, cursor)
        if pos == -1:
            pos = text.find(phrase)  # retry from start (order violation)
            if pos != -1:
                report.append(f"[{i}] phrase {phrase!r} found out of expected order (retried from start)")
        if pos == -1:
            report.append(f"[{i}] dropped phrase {phrase!r}: not found verbatim in text")
            continue
        s, e = pos, pos + len(phrase)
        if any(e > os_ and s < oe_ for os_, oe_ in seen):
            # шукаємо наступне входження, що не перетинається з уже зайнятими
            alt = text.find(phrase, e)
            found_alt = False
            while alt != -1:
                if not any(alt + len(phrase) > os_ and alt < oe_ for os_, oe_ in seen):
                    s, e = alt, alt + len(phrase)
                    found_alt = True
                    break
                alt = text.find(phrase, alt + 1)
            if not found_alt:
                report.append(f"[{i}] dropped phrase {phrase!r} at ({s},{e}): overlaps an earlier kept span, no free occurrence found")
                continue
        seen.append((s, e))
        kept.append([s, e, lbl])
        cursor = e
    return kept


def process(name):
    path = os.path.join(GOLD_DIR, f"blind_annotations_{name}_tasteset_phrase.json")
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    assert len(records) == 100, f"{name}: expected 100 records, got {len(records)}"
    report = []
    out = []
    for i, rec in enumerate(records):
        text = EXPECTED_TEXTS[i]
        kept = resolve_record(i, text, rec["entities"], report)
        out.append({"text": text, "label": kept})
    return out, report


def main():
    for name in ("C", "D"):
        records, report = process(name)
        out_path = os.path.join(GOLD_DIR, f"blind_annotations_{name}_tasteset_clean.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)
        report_path = os.path.join(GOLD_DIR, f"blind_annotations_{name}_tasteset_clean_report.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump({"fixes": report}, fh, ensure_ascii=False, indent=2)
        counts = {}
        zero = 0
        for r in records:
            if not r["label"]:
                zero += 1
            for s, e, lbl in r["label"]:
                counts[lbl] = counts.get(lbl, 0) + 1
        print(f"{name}: 100 records resolved, labels={counts}, zero-entity={zero}, dropped={len(report)}")
        for line in report:
            print(f"  - {line}")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
