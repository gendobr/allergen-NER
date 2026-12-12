"""
Санітарні перевірки golden-корпусу TASTEset -- todo.md розділ 9
("validate.py: спани в межах тексту, немає порожніх спанів, лейбли лише
зі схеми, немає перетинів (плоска розмітка)") + базова статистика для
data_statement_tasteset.md / iaa_report_tasteset.md.

Перевіряє:
  1. Послідовність idx (0..999, без пропусків/дублів).
  2. Кожен спан [start, end, label]: 0 <= start < end <= len(text) (не
     порожній, не за межами тексту).
  3. label -- лише зі схеми {ALLERGEN, ADDITIVE, DISCLAIMER, NEGATION}.
  4. Немає перетинів спанів у межах одного запису (плоска розмітка --
     проєкт свідомо не підтримує вкладені сутності, div.
     annotation_guidelines.md).
  5. text[start:end] не порожній і не складається лише з пробілів (спан на
     пробіл між словами -- ознака зсуву офсету).
  6. Узгодженість зі splits.json: кожен idx належить рівно одному спліту,
     об'єднання train+dev+test == усі idx золотого файлу.

Результат:
    Друкує звіт у stdout; ненульовий код виходу, якщо знайдено критичні
    помилки (пункти 2-4, 6). Пункт 5 -- лише попередження (є законні дуже
    короткі спани, напр. однолітерні скорочення).

Usage:
    python validate_tasteset.py
"""

import json
import os
import sys

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data", "TASTEset")
GOLDEN_PATH = os.path.join(DATA_DIR, "TASTEset.golden.jsonl")
SPLITS_PATH = os.path.join(DATA_DIR, "splits.json")
LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}


def spans_overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    with open(GOLDEN_PATH, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]

    errors = []
    warnings = []

    idxs = [r["idx"] for r in records]
    if idxs != list(range(len(records))):
        errors.append(f"idx не послідовний 0..{len(records) - 1}: перший розрив/аномалія в {idxs[:5]}...")

    n_entities = 0
    n_by_label = {l: 0 for l in LABELS}
    n_by_source = {}
    n_negative = 0
    n_short_span_warnings = 0

    for r in records:
        idx, text, spans = r["idx"], r["text"], r["label"]
        n_by_source[r.get("source", "?")] = n_by_source.get(r.get("source", "?"), 0) + 1
        if not spans:
            n_negative += 1

        parsed = []
        for sp in spans:
            if len(sp) != 3:
                errors.append(f"[{idx}] спан з неправильною кількістю полів: {sp!r}")
                continue
            s, e, label = sp
            if not isinstance(s, int) or not isinstance(e, int):
                errors.append(f"[{idx}] нецілі межі спану: {sp!r}")
                continue
            if s < 0 or e > len(text) or s >= e:
                errors.append(f"[{idx}] спан поза межами тексту або порожній: {sp!r} (len(text)={len(text)})")
                continue
            if label not in LABELS:
                errors.append(f"[{idx}] невідомий label: {label!r} у {sp!r}")
                continue
            surface = text[s:e]
            if not surface.strip():
                warnings.append(f"[{idx}] спан {sp!r} покриває лише пробіли: {surface!r}")
                n_short_span_warnings += 1
            parsed.append((s, e, label))
            n_entities += 1
            n_by_label[label] += 1

        for i in range(len(parsed)):
            for j in range(i + 1, len(parsed)):
                if spans_overlap(parsed[i], parsed[j]):
                    errors.append(f"[{idx}] перетин спанів: {parsed[i]} та {parsed[j]}")

    with open(SPLITS_PATH, encoding="utf-8") as fh:
        splits = json.load(fh)
    all_split_idxs = sorted(splits["train"] + splits["dev"] + splits["test"])
    if all_split_idxs != list(range(len(records))):
        missing = set(range(len(records))) - set(all_split_idxs)
        extra = set(all_split_idxs) - set(range(len(records)))
        errors.append(f"splits.json не покриває golden 1:1 -- відсутні: {sorted(missing)[:10]}, "
                       f"зайві: {sorted(extra)[:10]}")
    for name in ("train", "dev", "test"):
        seen = set()
        for i in splits[name]:
            if i in seen:
                errors.append(f"дубль idx {i} у spliti '{name}'")
            seen.add(i)

    print("=" * 70)
    print(f"ВАЛІДАЦІЯ TASTESET.golden.jsonl ({len(records)} записів)")
    print("=" * 70)
    print(f"Сутностей всього: {n_entities}")
    for label in sorted(n_by_label):
        print(f"  {label}: {n_by_label[label]}")
    print(f"\nЗаписів без жодної сутності (негативні приклади): {n_negative} "
          f"({n_negative / len(records):.1%})")
    print("\nДжерело по записах:")
    for src, n in sorted(n_by_source.items(), key=lambda kv: -kv[1]):
        print(f"  {src}: {n}")
    print(f"\nРозбиття (splits.json): train={len(splits['train'])}, "
          f"dev={len(splits['dev'])}, test={len(splits['test'])}")

    print(f"\nПопереджень: {len(warnings)}")
    for w in warnings[:20]:
        print(f"  WARN: {w}")
    if len(warnings) > 20:
        print(f"  ... ще {len(warnings) - 20}")

    print(f"\nПомилок: {len(errors)}")
    for e in errors[:50]:
        print(f"  ERROR: {e}")
    if len(errors) > 50:
        print(f"  ... ще {len(errors) - 50}")

    if errors:
        print("\nВАЛІДАЦІЯ НЕ ПРОЙДЕНА.")
        sys.exit(1)
    print("\nВалідація пройдена: критичних помилок не знайдено.")


if __name__ == "__main__":
    main()
