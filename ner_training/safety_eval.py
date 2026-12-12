"""
Safety-weighted оцінка NER-моделі (Фаза 5 дослідницького завдання).

Стандартний F1 трактує всі помилки однаково. Тут пропущений алерген
(false negative) — це небезпечна помилка (людина може з'їсти те, на що
має алергію), а зайве спрацювання (false positive) — лише незручність.
Тому FN і FP важать по-різному, і вага різна для різних міток:

  ALLERGEN    FN=10.0  — головний тип сутності, пропуск = пряма небезпека
  DISCLAIMER  FN=6.0   — пропущене "may contain" також ховає ризик,
                         але це попередження про ймовірність, не пряма
                         згадка інгредієнта, тож вага нижча за ALLERGEN
  ADDITIVE    FN=3.0   — частина добавок сама є алергеном (сульфіти,
                         соєвий лецитин), частина — ні; помірна вага
  NEGATION    FN=1.5   — пропуск NEGATION не створює прямої небезпеки:
                         система просто не дізнається про заявлений
                         "gluten-free" і залишиться консервативною
                         (за замовчуванням "безпечний" бік помилки)
  усі мітки  FP=1.0    — зайве спрацювання завжди дешеве (одиниця виміру)

Ваги — конфігурований дизайн-вибір (COST), а не універсальна константа;
задокументовані тут саме для відтворюваності й можливості змінити в
подальшій роботі.

Рахуємо DVA варіанти matching:
  - exact  — межі спану збігаються точно (як у стандартному spaCy scorer)
  - overlap — практичний "чи взагалі попередили" критерій: predicted-спан
    достатньо перетнутися з gold-спаном тим самим лейблом. Для safety-
    метрики overlap важливіший за exact: часткове виявлення все одно
    привертає увагу до небезпечної ділянки тексту.

Usage:
    python ner_training/safety_eval.py --model output/model-best --test test.spacy
"""

import argparse
import collections
import json
import os
import sys

import spacy
from spacy.tokens import DocBin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from normalization import normalize_allergen  # noqa: E402
from ner_training import weighted_ner  # noqa: E402,F401  -- реєструє фабрику weighted_ner

LABELS = ["ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"]

COST_FN = {"ALLERGEN": 10.0, "DISCLAIMER": 6.0, "ADDITIVE": 3.0, "NEGATION": 1.5}
COST_FP = {"ALLERGEN": 1.0, "DISCLAIMER": 1.0, "ADDITIVE": 1.0, "NEGATION": 1.0}

BETA = 5.0  # для F-beta: recall важить у BETA^2 разів більше за precision


def match_counts(gold_ents, pred_ents, label, mode):
    gold = [e for e in gold_ents if e.label_ == label]
    pred = [e for e in pred_ents if e.label_ == label]
    matched_gold = set()
    matched_pred = set()

    if mode == "exact":
        gold_index = {(e.start_char, e.end_char): i for i, e in enumerate(gold)}
        for j, p in enumerate(pred):
            key = (p.start_char, p.end_char)
            if key in gold_index and gold_index[key] not in matched_gold:
                matched_gold.add(gold_index[key])
                matched_pred.add(j)
    else:  # overlap
        for i, g in enumerate(gold):
            for j, p in enumerate(pred):
                if j in matched_pred:
                    continue
                if p.start_char < g.end_char and p.end_char > g.start_char:
                    matched_gold.add(i)
                    matched_pred.add(j)
                    break

    tp = len(matched_gold)
    fn = len(gold) - tp
    fp = len(pred) - len(matched_pred)
    missed = [gold[i] for i in range(len(gold)) if i not in matched_gold]
    return tp, fp, fn, missed


def fbeta(p, r, beta):
    if p == 0 and r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "output", "model-best"))
    ap.add_argument("--test", default=os.path.join(os.path.dirname(__file__), "test.spacy"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "safety_eval.json"))
    ap.add_argument("--dump-misses", type=int, default=50)
    ap.add_argument("--scope", choices=["all", "annex2"], default="all",
                    help="annex2: ALLERGEN-спани поза категоріями Annex II не рахуються ні як FN, ні як FP")
    ap.add_argument("--gazetteer-fallback", action="store_true",
                    help="після моделі додати ALLERGEN-спани з газетира, що не перетинаються з передбаченими сутностями")
    args = ap.parse_args()

    nlp = spacy.load(args.model)
    blank = spacy.blank("en")
    db = DocBin().from_disk(args.test)
    gold_docs = list(db.get_docs(blank.vocab))
    pred_docs = list(nlp.pipe((d.text for d in gold_docs), batch_size=256))
    if args.gazetteer_fallback:
        from ner_training.gazetteer_fallback import add_gazetteer_spans
        pred_docs = [add_gazetteer_spans(d) for d in pred_docs]

    stats = {
        mode: {label: collections.Counter() for label in LABELS}
        for mode in ("exact", "overlap")
    }
    allergen_category_stats = collections.Counter()  # category -> Counter(tp/fn)
    allergen_category_tp = collections.Counter()
    allergen_category_fn = collections.Counter()
    missed_samples = []
    negation_leaks = 0  # gold NEGATION spans з predicted ALLERGEN усередині

    def in_scope(ent):
        if args.scope == "all" or ent.label_ != "ALLERGEN":
            return True
        return normalize_allergen(ent.text)[0] is not None

    for gold_doc, pred_doc in zip(gold_docs, pred_docs):
        gold_ents = [e for e in gold_doc.ents if in_scope(e)]
        pred_ents = [e for e in pred_doc.ents if in_scope(e)]

        for mode in ("exact", "overlap"):
            for label in LABELS:
                tp, fp, fn, missed = match_counts(gold_ents, pred_ents, label, mode)
                c = stats[mode][label]
                c["tp"] += tp
                c["fp"] += fp
                c["fn"] += fn
                if mode == "overlap" and label == "ALLERGEN":
                    for m in missed:
                        cat, _ = normalize_allergen(m.text)
                        allergen_category_fn[cat or "UNKNOWN"] += 1
                        if len(missed_samples) < args.dump_misses:
                            missed_samples.append({"text": gold_doc.text[:200], "missed_span": m.text, "category": cat})
                    n_gold_allergen = sum(1 for e in gold_ents if e.label_ == "ALLERGEN")
                    n_missed = len(missed)
                    n_detected = n_gold_allergen - n_missed
                    for e in gold_ents:
                        if e.label_ != "ALLERGEN":
                            continue
                        cat, _ = normalize_allergen(e.text)
                        if e not in missed:
                            allergen_category_tp[cat or "UNKNOWN"] += 1

        gold_negations = [e for e in gold_ents if e.label_ == "NEGATION"]
        pred_allergens = [e for e in pred_ents if e.label_ == "ALLERGEN"]
        for neg in gold_negations:
            if any(a.start_char < neg.end_char and a.end_char > neg.start_char for a in pred_allergens):
                negation_leaks += 1

    print("=== Standard vs. safety-relevant (overlap) recall, per label ===")
    print(f"{'label':12} {'exact P':>8} {'exact R':>8} {'exact F1':>9} | {'ovl P':>8} {'ovl R':>8} {'ovl F1':>8} {f'F{BETA:.0f}(ovl)':>9}")
    summary = {"scope": args.scope, "cost_fn": COST_FN, "cost_fp": COST_FP, "beta": BETA, "labels": {}}
    weighted_cost = 0.0
    weighted_positives = 0.0
    for label in LABELS:
        e = stats["exact"][label]
        o = stats["overlap"][label]
        ep = e["tp"] / (e["tp"] + e["fp"]) if (e["tp"] + e["fp"]) else 0.0
        er = e["tp"] / (e["tp"] + e["fn"]) if (e["tp"] + e["fn"]) else 0.0
        ef1 = 2 * ep * er / (ep + er) if (ep + er) else 0.0
        op = o["tp"] / (o["tp"] + o["fp"]) if (o["tp"] + o["fp"]) else 0.0
        orr = o["tp"] / (o["tp"] + o["fn"]) if (o["tp"] + o["fn"]) else 0.0
        of1 = 2 * op * orr / (op + orr) if (op + orr) else 0.0
        ofb = fbeta(op, orr, BETA)
        print(f"{label:12} {ep:8.4f} {er:8.4f} {ef1:9.4f} | {op:8.4f} {orr:8.4f} {of1:8.4f} {ofb:9.4f}")

        wf = COST_FN[label] * o["fn"]
        wp = COST_FP[label] * o["fp"]
        weighted_cost += wf + wp
        weighted_positives += COST_FN[label] * (o["tp"] + o["fn"])

        summary["labels"][label] = {
            "exact": dict(e), "overlap": dict(o),
            "exact_P": ep, "exact_R": er, "exact_F1": ef1,
            "overlap_P": op, "overlap_R": orr, "overlap_F1": of1,
            "overlap_Fbeta": ofb,
        }

    safety_score = 1 - weighted_cost / weighted_positives if weighted_positives else None
    weighted_recall = sum(
        COST_FN[l] * stats["overlap"][l]["tp"] for l in LABELS
    ) / weighted_positives if weighted_positives else None

    print(f"\nCost-weighted Safety Score (1 = perfect, weighted by COST_FN/COST_FP above): {safety_score:.4f}")
    print(f"Cost-weighted recall (weighted by COST_FN, overlap matching):                 {weighted_recall:.4f}")

    print("\n=== ALLERGEN recall by canonical category (overlap matching, hardest first) ===")
    print(f"{'category':16} {'gold':>6} {'detected':>9} {'recall':>7}")
    cat_rows = []
    for cat in set(list(allergen_category_tp.keys()) + list(allergen_category_fn.keys())):
        tp_c = allergen_category_tp[cat]
        fn_c = allergen_category_fn[cat]
        total = tp_c + fn_c
        recall = tp_c / total if total else None
        cat_rows.append((cat, total, tp_c, recall))
    cat_rows.sort(key=lambda r: (r[3] is None, r[3]))
    for cat, total, tp_c, recall in cat_rows:
        print(f"{cat:16} {total:6d} {tp_c:9d} {('%.3f' % recall) if recall is not None else 'n/a':>7}")

    print(f"\n=== NEGATION leak check ===")
    n_negations = sum(1 for d in gold_docs for e in d.ents if e.label_ == "NEGATION")
    print(f"gold NEGATION spans where model also predicted an overlapping ALLERGEN: {negation_leaks}/{n_negations}")
    print("(this would mean e.g. 'gluten-free' text also got tagged as containing gluten -> false alarm, not a missed real allergen)")

    summary["safety_score"] = safety_score
    summary["weighted_recall"] = weighted_recall
    summary["allergen_category_recall"] = {
        cat: {"gold": total, "detected": tp_c, "recall": recall}
        for cat, total, tp_c, recall in cat_rows
    }
    summary["negation_leaks"] = {"count": negation_leaks, "total_gold_negations": n_negations}
    summary["missed_allergen_samples"] = missed_samples

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\nSaved full results to {args.out}")


if __name__ == "__main__":
    main()
