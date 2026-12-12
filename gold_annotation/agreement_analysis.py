"""
Inter-annotator agreement між двома незалежними сліпими LLM-анотаторами
(blind_annotations_A.json / blind_annotations_B.json) — крок 3 плану
"2 LLM, сліпий режим" для Phase 1 дослідницького завдання.

Рахує:
1. Span-level F1 (A vs B, симетрично) — exact-match і IoU>=0.5 partial-match,
   загалом і по кожному лейблу.
2. Token-level Cohen's kappa по категоріях {O, ALLERGEN, ADDITIVE,
   DISCLAIMER, NEGATION} — токенізація простим regex \\S+, кожному токену
   присвоюється лейбл спану, який його покриває (або O).
3. Список текстів з найбільшою розбіжністю (для аджудикації, крок 4).

Usage:
    python agreement_analysis.py
"""

import json
import re
from collections import Counter

LABELS = ["ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def spans_of(rec):
    return [(s, e, lbl) for s, e, lbl in rec["label"]]


def iou(a, b):
    s1, e1 = a
    s2, e2 = b
    inter = max(0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union else 0.0


def match_spans(spans_a, spans_b, iou_threshold=1.0):
    """Жадібне зіставлення: для exact (iou_threshold=1.0) -> точний збіг
    start/end/label; для partial (0.5) -> IoU>=poріг і однаковий label."""
    used_b = set()
    tp = 0
    matched_pairs = []
    for i, (sa, ea, la) in enumerate(spans_a):
        best_j, best_iou = None, 0.0
        for j, (sb, eb, lb) in enumerate(spans_b):
            if j in used_b or lb != la:
                continue
            v = iou((sa, ea), (sb, eb))
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j is not None and best_iou >= iou_threshold:
            used_b.add(best_j)
            tp += 1
            matched_pairs.append((i, best_j))
    fp = len(spans_a) - tp  # спани A без пари в B
    fn = len(spans_b) - tp  # спани B без пари в A
    return tp, fp, fn, matched_pairs


def precision_recall_f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def tokenize(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def token_labels(text, spans):
    toks = tokenize(text)
    labels = ["O"] * len(toks)
    for i, (ts, te) in enumerate(toks):
        for s, e, lbl in spans:
            if ts < e and te > s:  # перетин токена зі спаном
                labels[i] = lbl
                break
    return labels


def cohens_kappa(seq_a, seq_b, categories):
    n = len(seq_a)
    assert n == len(seq_b)
    po = sum(1 for a, b in zip(seq_a, seq_b) if a == b) / n

    count_a = Counter(seq_a)
    count_b = Counter(seq_b)
    pe = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)

    if pe == 1.0:
        return 1.0, po, pe
    kappa = (po - pe) / (1 - pe)
    return kappa, po, pe


def main():
    data_a = load("blind_annotations_A.json")
    data_b = load("blind_annotations_B.json")
    assert len(data_a) == len(data_b) == 100

    # --- 1. Span-level F1 (загалом і по лейблу) ---
    print("=" * 70)
    print("SPAN-LEVEL AGREEMENT (A vs B, симетрично)")
    print("=" * 70)

    for mode, thr in (("EXACT match", 1.0), ("IoU>=0.5 partial match", 0.5)):
        tp_total, fp_total, fn_total = 0, 0, 0
        per_label = {lbl: [0, 0, 0] for lbl in LABELS}  # tp, fp, fn

        for rec_a, rec_b in zip(data_a, data_b):
            assert rec_a["text"] == rec_b["text"], "тексти в A і B не збігаються за порядком!"
            spans_a = spans_of(rec_a)
            spans_b = spans_of(rec_b)
            tp, fp, fn, _ = match_spans(spans_a, spans_b, iou_threshold=thr)
            tp_total += tp
            fp_total += fp
            fn_total += fn

            for lbl in LABELS:
                sa = [s for s in spans_a if s[2] == lbl]
                sb = [s for s in spans_b if s[2] == lbl]
                tp_l, fp_l, fn_l, _ = match_spans(sa, sb, iou_threshold=thr)
                per_label[lbl][0] += tp_l
                per_label[lbl][1] += fp_l
                per_label[lbl][2] += fn_l

        p, r, f1 = precision_recall_f1(tp_total, fp_total, fn_total)
        print(f"\n--- {mode} ---")
        print(f"Загалом: TP={tp_total} FP={fp_total} FN={fn_total}  "
              f"P={p:.3f} R={r:.3f} F1={f1:.3f}  (F1 тут = symmetric agreement)")
        for lbl in LABELS:
            tp_l, fp_l, fn_l = per_label[lbl]
            p_l, r_l, f1_l = precision_recall_f1(tp_l, fp_l, fn_l)
            print(f"  {lbl:12} TP={tp_l:4} FP={fp_l:4} FN={fn_l:4}  "
                  f"P={p_l:.3f} R={r_l:.3f} F1={f1_l:.3f}")

    # --- 2. Token-level Cohen's kappa ---
    print("\n" + "=" * 70)
    print("TOKEN-LEVEL COHEN'S KAPPA (категорії: O + 4 лейбли)")
    print("=" * 70)

    all_a, all_b = [], []
    for rec_a, rec_b in zip(data_a, data_b):
        la = token_labels(rec_a["text"], spans_of(rec_a))
        lb = token_labels(rec_b["text"], spans_of(rec_b))
        assert len(la) == len(lb)
        all_a.extend(la)
        all_b.extend(lb)

    categories = ["O"] + LABELS
    kappa, po, pe = cohens_kappa(all_a, all_b, categories)
    print(f"\nВсього токенів: {len(all_a)}")
    print(f"Observed agreement (po) = {po:.4f}")
    print(f"Expected agreement (pe) = {pe:.4f}")
    print(f"Cohen's kappa = {kappa:.4f}")

    # kappa окремо по кожному лейблу (binary: цей лейбл vs все інше)
    print("\nBinary kappa по кожній категорії (лейбл vs решта):")
    for cat in categories:
        bin_a = [1 if x == cat else 0 for x in all_a]
        bin_b = [1 if x == cat else 0 for x in all_b]
        k, po_c, pe_c = cohens_kappa(bin_a, bin_b, [0, 1])
        n_a = sum(bin_a)
        n_b = sum(bin_b)
        print(f"  {cat:12} kappa={k:.4f}  (A позначив {n_a} токенів, B — {n_b})")

    # --- 3. Тексти з найбільшою розбіжністю ---
    print("\n" + "=" * 70)
    print("ТЕКСТИ З НАЙБІЛЬШОЮ РОЗБІЖНІСТЮ (для аджудикації)")
    print("=" * 70)

    diffs = []
    for idx, (rec_a, rec_b) in enumerate(zip(data_a, data_b)):
        spans_a = spans_of(rec_a)
        spans_b = spans_of(rec_b)
        tp, fp, fn, _ = match_spans(spans_a, spans_b, iou_threshold=0.5)
        disagreement = fp + fn  # спани без партнера з обох боків
        if disagreement > 0:
            diffs.append((disagreement, idx, tp, fp, fn))

    diffs.sort(reverse=True)
    print(f"\nТекстів без жодної розбіжності (IoU>=0.5): {100 - len(diffs)} / 100")
    print(f"Текстів з >=1 розбіжністю: {len(diffs)} / 100\n")
    print("Топ-15 найбільш розбіжних текстів (idx, unmatched_A_or_B, tp, fp, fn):")
    for disagreement, idx, tp, fp, fn in diffs[:15]:
        print(f"  text[{idx}]: розбіжність={disagreement}  tp={tp} fp(A-only)={fp} fn(B-only)={fn}")

    with open("agreement_diffs.json", "w", encoding="utf-8") as f:
        json.dump(
            [{"idx": idx, "disagreement": d, "tp": tp, "fp_a_only": fp, "fn_b_only": fn}
             for d, idx, tp, fp, fn in diffs],
            f, ensure_ascii=False, indent=2,
        )
    print("\nПовний список розбіжностей збережено у agreement_diffs.json")


if __name__ == "__main__":
    main()
