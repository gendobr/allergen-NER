"""
Готує train/dev/test корпус для spaCy NER із силует-розмітки
data/OpenFoodFacts_for_annotation/part_NNN.annotated.jsonl.

Розмітка в цих файлах — евристична (gazetteer/regex) попередня розмітка
(див. annotate_openfoodfacts.py), не перевірена вручну людиною-анотатором.
Це прийнятно як "silver standard" для першої версії моделі, але якість
фінального NER обмежена якістю цієї розмітки.

Кроки:
1. Зчитує всі part_*.annotated.jsonl.
2. Відкидає патологічні приклади (текст > MAX_CHARS символів — це
   пошкоджені/сміттєві рядки, а не реальні етикетки).
3. Ділить на train/dev/test (детермінований split за хешем тексту,
   а не за випадковим seed, щоб розбиття було відтворюваним і стабільним
   між повторними запусками при появі нових part_*.jsonl).
4. Вирівнює character-offset мітки на межі токенів spaCy blank("en")
   і зберігає DocBin (.spacy) для train/dev/test.
"""

import argparse
import glob
import hashlib
import json
import os

import spacy
from spacy.tokens import DocBin

MAX_CHARS = 5000
LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}


def split_for(text: str) -> str:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    bucket = h % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "dev"
    return "test"


def load_examples(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "part_*.annotated.jsonl")))
    if not files:
        raise SystemExit(f"No part_*.annotated.jsonl files found in {data_dir}")
    seen = set()
    for path in files:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj["text"]
                if len(text) > MAX_CHARS:
                    continue
                if text in seen:
                    continue
                seen.add(text)
                labels = [
                    (start, end, label)
                    for start, end, label in obj.get("label", [])
                    if label in LABELS
                ]
                yield text, labels


def build_docbin(nlp, examples):
    db = DocBin()
    n_total = 0
    n_dropped = 0
    for text, labels in examples:
        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in labels:
            n_total += 1
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span is None:
                n_dropped += 1
                continue
            ents.append(span)
        # ALLERGEN spans nest inside larger silver spans very rarely, but
        # guard against any accidental char-offset overlap surviving to here.
        ents = spacy.util.filter_spans(ents)
        doc.ents = ents
        db.add(doc)
    return db, n_total, n_dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "OpenFoodFacts_for_annotation"),
    )
    ap.add_argument("--out-dir", default=os.path.dirname(__file__))
    args = ap.parse_args()

    nlp = spacy.blank("en")

    buckets = {"train": [], "dev": [], "test": []}
    for text, labels in load_examples(args.data_dir):
        buckets[split_for(text)].append((text, labels))

    for split, examples in buckets.items():
        db, n_total, n_dropped = build_docbin(nlp, examples)
        out_path = os.path.join(args.out_dir, f"{split}.spacy")
        db.to_disk(out_path)
        print(
            f"{split}: {len(examples)} examples, {n_total} entities, "
            f"{n_dropped} dropped on token alignment ({n_dropped / max(n_total, 1):.2%}) "
            f"-> {out_path}"
        )


if __name__ == "__main__":
    main()
