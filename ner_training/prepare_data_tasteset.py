"""
Готує train/dev/test корпус для spaCy NER з TASTEset.golden.jsonl --
аналог prepare_data.py (OFF), але для TASTEset: golden-розмітка тут не
силует-евристика, а злиття людської розмітки (67.7% записів) і 4-way
LLM-аджудикації як fallback для решти (build_golden_tasteset.py) --
див. джерело-в-записі ("source": "human:*" | "llm_4way") у самому golden
файлі для прозорості якості на рівні запису.

На відміну від OFF (108 862 записи, 90/5/5), TASTEset лише 1000 записів --
train/dev/test розбиття НЕ рахується тут повторно, а зчитується з
data/TASTEset/splits.json (gold_annotation/split_tasteset.py, 70/15/15,
детермінований MD5-хеш-за-текстом) -- єдине джерело правди, спільне з
gold_annotation/to_conll_tasteset.py, щоб .spacy і .conll описували той
самий поділ на записи.

Токенізація/вирівнювання -- ідентично prepare_data.py: spacy.blank("en"),
char_span(..., alignment_mode="contract"), filter_spans() для захисту від
випадкових перетинів.

Результат:
    ner_training/tasteset_train.spacy
    ner_training/tasteset_dev.spacy
    ner_training/tasteset_test.spacy

Usage:
    python prepare_data_tasteset.py
"""

import argparse
import json
import os

import spacy
from spacy.tokens import DocBin

LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}
GOLD_ANNOTATION_DIR = os.path.join(os.path.dirname(__file__), "..", "gold_annotation")
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "TASTEset")


def load_records(data_dir):
    golden_path = os.path.join(data_dir, "TASTEset.golden.jsonl")
    splits_path = os.path.join(data_dir, "splits.json")
    with open(golden_path, encoding="utf-8") as fh:
        records = {r["idx"]: r for r in (json.loads(line) for line in fh)}
    with open(splits_path, encoding="utf-8") as fh:
        splits = json.load(fh)
    return records, splits


def build_docbin(nlp, records, idxs, labels_set):
    db = DocBin()
    n_total = 0
    n_dropped = 0
    for idx in idxs:
        r = records[idx]
        text = r["text"]
        labels = [(s, e, label) for s, e, label in r["label"] if label in labels_set]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=os.path.dirname(__file__))
    ap.add_argument("--labels", default=",".join(sorted(LABELS)),
                     help="кома-розділений список міток для включення (решта ігнорується); "
                          "за замовчуванням усі 4")
    ap.add_argument("--out-suffix", default="",
                     help="суфікс до імені вихідного файлу, напр. '_3lab' -> tasteset_train_3lab.spacy")
    args = ap.parse_args()
    labels_set = {lbl.strip() for lbl in args.labels.split(",") if lbl.strip()}

    nlp = spacy.blank("en")
    records, splits = load_records(args.data_dir)

    for split in ("train", "dev", "test"):
        idxs = splits[split]
        db, n_total, n_dropped = build_docbin(nlp, records, idxs, labels_set)
        out_path = os.path.join(args.out_dir, f"tasteset_{split}{args.out_suffix}.spacy")
        db.to_disk(out_path)
        print(
            f"{split}: {len(idxs)} examples, {n_total} entities, "
            f"{n_dropped} dropped on token alignment ({n_dropped / max(n_total, 1):.2%}) "
            f"-> {out_path}"
        )


if __name__ == "__main__":
    main()
