"""
Аугментація train-спліту TASTEset двома способами:

1. Словникова підміна спанів (dict): для кожного ALLERGEN-спану, що
   нормалізується до відомої категорії Annex II
   (normalization/allergen_categories.py -- ALLERGEN_TERMS), генерує копії
   запису з цим спаном, заміненим на інший термін тієї ж категорії
   (напр. "milk" -> "mozzarella"). Варіює сам спан, контекст навколо
   лишається той самий.

2. Рекомбінація фрагментів (recombine): TASTEset-записи -- це списки
   інгредієнтів, один на рядок (`\\n`-роздільник), і жодна сутність не
   перетинає межу рядка (перевірено на всьому датасеті). Тому кожен запис
   можна розбити на рядки-фрагменти, зберегти рядки з сутностями незмінними,
   а решту (filler) рядків замінити випадковими рядками з пулу всіх train-
   фрагментів і перемішати порядок -- це варіює текст НАВКОЛО спану замість
   самого спану, доповнюючи спосіб (1).

Офсети сутностей перераховуються мехнічно після кожної трансформації
(довжина тексту змінюється).

Торкається лише TRAIN-спліту (gold_annotation/split_tasteset.py) -- dev/test
лишаються без змін, інакше аугментовані варіанти "гарантованої" відповіді
просочились би в оцінку.

Результат:
    ner_training/tasteset_train_augmented.spacy
    -- оригінальні train-приклади + обидва види аугментації, той самий
    tokenizer/char_span-вирівнювання, що й prepare_data_tasteset.py.
    tasteset_train.spacy (без аугментації) лишається недоторканим для
    порівняння.

Usage:
    python augment_tasteset.py [--multiplier 2] [--recombine-multiplier 2]
                                [--recombine-replace-prob 0.7] [--seed 0]
"""

import argparse
import collections
import json
import os
import random
import sys

import spacy
from spacy.tokens import DocBin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from annotate_openfoodfacts import ALLERGEN_TERMS  # noqa: E402
from normalization.allergen_categories import normalize_allergen  # noqa: E402

LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "TASTEset")


def load_records(data_dir):
    golden_path = os.path.join(data_dir, "TASTEset.golden.jsonl")
    splits_path = os.path.join(data_dir, "splits.json")
    with open(golden_path, encoding="utf-8") as fh:
        records = {r["idx"]: r for r in (json.loads(line) for line in fh)}
    with open(splits_path, encoding="utf-8") as fh:
        splits = json.load(fh)
    return records, splits


def augment_record(record, rng):
    """Повертає новий (text, labels) із заміненими ALLERGEN-спанами відомих
    категорій, або None, якщо в записі немає що замінити."""
    text = record["text"]
    labels = sorted(
        ((s, e, label) for s, e, label in record["label"] if label in LABELS),
        key=lambda t: t[0],
    )

    replacements = {}  # index in `labels` -> нове слово
    any_replaced = False
    for i, (start, end, label) in enumerate(labels):
        if label != "ALLERGEN":
            continue
        span_text = text[start:end]
        category, match_type = normalize_allergen(span_text)
        if category is None:
            continue
        pool = [t for t in ALLERGEN_TERMS[category] if t.lower() != span_text.strip().lower()]
        if not pool:
            continue
        replacements[i] = rng.choice(pool)
        any_replaced = True

    if not any_replaced:
        return None

    new_text_parts = []
    new_labels = []
    cursor = 0
    for i, (start, end, label) in enumerate(labels):
        new_text_parts.append(text[cursor:start])
        replacement = replacements.get(i)
        span_text = replacement if replacement is not None else text[start:end]
        new_start = sum(len(p) for p in new_text_parts)
        new_text_parts.append(span_text)
        new_end = new_start + len(span_text)
        new_labels.append([new_start, new_end, label])
        cursor = end
    new_text_parts.append(text[cursor:])

    return "".join(new_text_parts), new_labels


def split_fragments(record):
    """Розбиває текст запису на рядки-фрагменти (`\\n`-роздільник), кожен із
    власним локальним списком сутностей. Повертає None, якщо хоч одна
    сутність перетинає межу рядка (на реальному датасеті такого не
    трапляється, але це дешева й важлива перевірка безпеки)."""
    text = record["text"]
    labels = sorted(
        ((s, e, label) for s, e, label in record["label"] if label in LABELS),
        key=lambda t: t[0],
    )
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]

    fragments = []
    pos = 0
    for line in lines:
        line_start, line_end = pos, pos + len(line)
        frag_labels = []
        for s, e, label in labels:
            if s >= line_start and e <= line_end:
                frag_labels.append((s - line_start, e - line_start, label))
            elif s < line_end and e > line_start:
                return None  # сутність перетинає межу рядка -- небезпечно
        fragments.append((line, frag_labels))
        pos = line_end + 1  # +1 за символ "\n"
    return fragments


def augment_record_recombine(fragments, fragment_pool, rng, replace_prob):
    """Зберігає рядки з сутностями незмінними, замінює решту (filler) рядків
    випадковими з `fragment_pool` і перемішує порядок. Повертає (text, labels)
    або None, якщо в записі немає жодного рядка з сутністю (нема що
    зберігати -- рекомбінація без анкера не має сенсу)."""
    entity_idxs = {i for i, (_, labs) in enumerate(fragments) if labs}
    if not entity_idxs:
        return None

    new_fragments = []
    for i, frag in enumerate(fragments):
        if i in entity_idxs or rng.random() >= replace_prob:
            new_fragments.append(frag)
        else:
            new_fragments.append(rng.choice(fragment_pool))
    rng.shuffle(new_fragments)

    return compose_fragments(new_fragments)


def compose_fragments(fragments):
    """Склеює рядки-фрагменти в текст (з "\\n" після кожного) і перераховує
    локальні офсети сутностей у глобальні."""
    cursor = 0
    text_parts = []
    new_labels = []
    for frag_text, frag_labels in fragments:
        for s, e, label in frag_labels:
            new_labels.append((cursor + s, cursor + e, label))
        text_parts.append(frag_text)
        cursor += len(frag_text) + 1  # +1 за "\n", який вставить join

    return "\n".join(text_parts) + "\n", new_labels


def replace_one(record, start, end, new_word):
    """Замінює один ALLERGEN-спан [start:end) на new_word, решту сутностей
    перераховує. Повертає (text, labels)."""
    text = record["text"]
    labels = sorted(
        ((s, e, label) for s, e, label in record["label"] if label in LABELS),
        key=lambda t: t[0],
    )
    parts = []
    new_labels = []
    cursor = 0
    for s, e, label in labels:
        parts.append(text[cursor:s])
        word = new_word if (s, e) == (start, end) else text[s:e]
        new_start = sum(len(p) for p in parts)
        parts.append(word)
        new_labels.append([new_start, new_start + len(word), label])
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts), new_labels


# шаблони для вставки рядка з терміном (категорії без джерельних спанів у train)
INSERT_TEMPLATES = ["{t}", "1 tbsp {t}", "2 cups {t}", "{T}, divided", "3 oz {t}, softened", "{t}, to taste"]


def make_insert_line(term, rng):
    """Повертає (line, start, end) рядка-інгредієнта з термом; start/end --
    межі самого терміну всередині рядка."""
    tpl = rng.choice(INSERT_TEMPLATES)
    slot = "{T}" if "{T}" in tpl else "{t}"
    before, after = tpl.split(slot)
    surface = term.capitalize() if slot == "{T}" else term
    return before + surface + after, len(before), len(before) + len(surface)


def build_docbin(nlp, texts_and_labels):
    db = DocBin()
    n_total = 0
    n_dropped = 0
    for text, labels in texts_and_labels:
        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in labels:
            n_total += 1
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span is None:
                n_dropped += 1
                continue
            ents.append(span)
        ents = spacy.util.filter_spans(ents)
        doc.ents = ents
        db.add(doc)
    return db, n_total, n_dropped


def main():
    global LABELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=os.path.dirname(__file__))
    ap.add_argument("--multiplier", type=int, default=2, help="скільки словникових копій на придатний запис")
    ap.add_argument("--recombine-multiplier", type=int, default=2,
                     help="скільки копій-рекомбінацій фрагментів на придатний запис")
    ap.add_argument("--recombine-replace-prob", type=float, default=0.7,
                     help="імовірність заміни filler-рядка випадковим із пулу")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balance", action="store_true",
                    help="словникова підміна з рівномірним вибором категорії (а не за частотою джерел); "
                         "категорії без джерельних спанів у train отримують вставку рядка з термом")
    ap.add_argument("--boost-categories", default="fish,molluscs,lupin,sulphites",
                    help="категорії, яким у --balance підвищується вага вибору")
    ap.add_argument("--boost", type=float, default=2.0, help="множник ваги для --boost-categories")
    ap.add_argument("--out-name", default="tasteset_train_augmented.spacy")
    ap.add_argument("--labels", default=",".join(sorted(LABELS)),
                     help="кома-розділений список міток для включення (решта ігнорується); "
                          "за замовчуванням усі 4")
    args = ap.parse_args()
    LABELS = {lbl.strip() for lbl in args.labels.split(",") if lbl.strip()}

    rng = random.Random(args.seed)
    nlp = spacy.blank("en")
    records, splits = load_records(args.data_dir)
    train_idxs = splits["train"]

    texts_and_labels = []
    n_augmented = 0
    n_eligible = 0
    for idx in train_idxs:
        r = records[idx]
        labels = [(s, e, label) for s, e, label in r["label"] if label in LABELS]
        texts_and_labels.append((r["text"], labels))

        has_allergen = any(label == "ALLERGEN" for _, _, label in labels)
        if not has_allergen:
            continue
        n_eligible += 1
        if args.balance:
            continue  # словникова підміна нижче, зведена по категоріях
        for _ in range(args.multiplier):
            result = augment_record(r, rng)
            if result is not None:
                texts_and_labels.append(result)
                n_augmented += 1

    if args.balance:
        cats = sorted(ALLERGEN_TERMS)
        boost = {c.strip() for c in args.boost_categories.split(",") if c.strip()}
        weights = [args.boost if c in boost else 1.0 for c in cats]

        by_cat = collections.defaultdict(list)  # category -> [(idx, start, end)] джерельних спанів
        for idx in train_idxs:
            r = records[idx]
            for s, e, label in r["label"]:
                if label != "ALLERGEN":
                    continue
                cat, _ = normalize_allergen(r["text"][s:e])
                if cat is not None:
                    by_cat[cat].append((idx, s, e))

        frags_all = {idx: split_fragments(records[idx]) for idx in train_idxs}
        insert_pool = [idx for idx in train_idxs if frags_all[idx] is not None]

        # бюджет той самий, що й у словниковій аугментації без --balance
        budget = args.multiplier * n_eligible
        n_subst = collections.Counter()
        n_insert = collections.Counter()
        for _ in range(budget):
            cat = rng.choices(cats, weights=weights)[0]
            if by_cat[cat]:
                idx, s, e = rng.choice(by_cat[cat])
                orig = records[idx]["text"][s:e].strip().lower()
                pool = [t for t in ALLERGEN_TERMS[cat] if t.lower() != orig]
                if not pool:
                    continue
                texts_and_labels.append(replace_one(records[idx], s, e, rng.choice(pool)))
                n_subst[cat] += 1
            else:
                idx = rng.choice(insert_pool)
                line, ts, te = make_insert_line(rng.choice(ALLERGEN_TERMS[cat]), rng)
                frags = list(frags_all[idx])
                frags.insert(rng.randrange(len(frags) + 1), (line, [(ts, te, "ALLERGEN")]))
                texts_and_labels.append(compose_fragments(frags))
                n_insert[cat] += 1
            n_augmented += 1

        print("balance: підміна / вставка за категоріями:")
        for cat in cats:
            print(f"  {cat:16} підміна={n_subst[cat]:4d} вставка={n_insert[cat]:4d}"
                  f"{'  (boost)' if cat in boost else ''}")

    fragment_cache = {idx: split_fragments(records[idx]) for idx in train_idxs}
    fragment_pool = [
        frag
        for frs in fragment_cache.values() if frs is not None
        for frag in frs
        if frag[0].strip()
    ]

    n_recombined = 0
    n_entity_records = 0
    for idx in train_idxs:
        frags = fragment_cache[idx]
        if frags is None or not any(labs for _, labs in frags):
            continue
        n_entity_records += 1
        for _ in range(args.recombine_multiplier):
            result = augment_record_recombine(frags, fragment_pool, rng, args.recombine_replace_prob)
            if result is not None:
                texts_and_labels.append(result)
                n_recombined += 1

    db, n_total, n_dropped = build_docbin(nlp, texts_and_labels)
    out_path = os.path.join(args.out_dir, args.out_name)
    db.to_disk(out_path)

    print(f"train (оригінал): {len(train_idxs)} записів, з них {n_eligible} мають ALLERGEN "
          f"відомої категорії, {n_entity_records} мають хоч якусь сутність")
    print(f"словникова підміна: {n_augmented} нових записів (multiplier={args.multiplier})")
    print(f"рекомбінація фрагментів: {n_recombined} нових записів "
          f"(multiplier={args.recombine_multiplier}, replace_prob={args.recombine_replace_prob})")
    print(f"разом у {out_path}: {len(texts_and_labels)} записів, {n_total} ентіті, "
          f"{n_dropped} dropped on token alignment ({n_dropped / max(n_total, 1):.2%})")


if __name__ == "__main__":
    main()
