"""
Inter-annotator agreement серед 4 незалежних сліпих LLM-анотаторів TASTEset
(A/B/C=ChatGPT/D=Gemini) -- аналог agreement_analysis_4way.py (OFF), той самий
код, лише інші вхідні файли й без OFF-специфічного "_excluded" виключення:
clean_blind_annotations_tasteset.py не виключає цілі записи -- він лише
відкидає окремі биті спани (див. report-файли) і завжди лишає 100/100
записів на анотатора. Тому valid_idx_for тут завжди повертає всі 100 (функція
лишена для структурної симетрії з OFF-скриптом і на випадок майбутніх
виключень).

Рахує:
1. Попарний span-level F1 (exact + IoU>=0.5 partial) для всіх 6 пар.
2. Попарна token-level Cohen's kappa для всіх 6 пар.
3. Token-level Fleiss' kappa для всіх 4 анотаторів разом (100 спільних записів).
4. Тексти з найбільшою розбіжністю (для аджудикації).

Usage:
    python agreement_analysis_4way_tasteset.py
"""

import json
from itertools import combinations

from agreement_analysis import (
    LABELS,
    spans_of,
    match_spans,
    precision_recall_f1,
    token_labels,
    cohens_kappa,
)

ANNOTATORS = ["A", "B", "C", "D"]
FILES = {
    "A": "blind_annotations_A_tasteset.json",
    "B": "blind_annotations_B_tasteset.json",
    "C": "blind_annotations_C_tasteset_clean.json",
    "D": "blind_annotations_D_tasteset_clean.json",
}


def load_all():
    """Текст кожного запису примусово замінюється на канонічний рядок з
    blind_sample_texts_tasteset.json (за індексом) -- та сама конвенція, що й
    у clean_blind_annotations_tasteset.py для C/D. B виявив той самий клас
    артефакту (агент дописував зайвий кінцевий '\\n' при ехо тексту в усіх
    100 записах), і жоден спан у B не посилається на цей зайвий символ,
    тож підміна безпечна. Робимо це тут для всіх чотирьох файлів, а не лише
    для B, щоб порівняння спирались на один і той самий канонічний текст,
    а не на assert рівності "echo"-полів, які різні анотатори відтворюють
    з дрібними неконтрольованими відхиленнями."""
    with open("blind_sample_texts_tasteset.json", encoding="utf-8") as fh:
        canonical = json.load(fh)
    data = {name: json.load(open(path, encoding="utf-8")) for name, path in FILES.items()}
    for name, recs in data.items():
        assert len(recs) == 100, f"{name}: {len(recs)} != 100"
        for i, r in enumerate(recs):
            r["text"] = canonical[i]
    return data


def valid_idx_for(name, data):
    return {i for i, rec in enumerate(data[name]) if not rec.get("_excluded")}


def common_idx(names, data, valid):
    idx = set(range(100))
    for n in names:
        idx &= valid[n]
    return sorted(idx)


def pairwise_span_f1(name_a, name_b, data, idx_list, mode_thr):
    tp_total, fp_total, fn_total = 0, 0, 0
    per_label = {lbl: [0, 0, 0] for lbl in LABELS}
    for i in idx_list:
        rec_a, rec_b = data[name_a][i], data[name_b][i]
        assert rec_a["text"] == rec_b["text"]
        sa, sb = spans_of(rec_a), spans_of(rec_b)
        tp, fp, fn, _ = match_spans(sa, sb, iou_threshold=mode_thr)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        for lbl in LABELS:
            la = [s for s in sa if s[2] == lbl]
            lb = [s for s in sb if s[2] == lbl]
            tp_l, fp_l, fn_l, _ = match_spans(la, lb, iou_threshold=mode_thr)
            per_label[lbl][0] += tp_l
            per_label[lbl][1] += fp_l
            per_label[lbl][2] += fn_l
    p, r, f1 = precision_recall_f1(tp_total, fp_total, fn_total)
    return {
        "n_texts": len(idx_list),
        "overall": {"tp": tp_total, "fp": fp_total, "fn": fn_total, "precision": p, "recall": r, "f1": f1},
        "per_label": {
            lbl: dict(zip(("tp", "fp", "fn", "precision", "recall", "f1"),
                          (*per_label[lbl], *precision_recall_f1(*per_label[lbl]))))
            for lbl in LABELS
        },
    }


def pairwise_token_kappa(name_a, name_b, data, idx_list):
    all_a, all_b = [], []
    for i in idx_list:
        rec_a, rec_b = data[name_a][i], data[name_b][i]
        la = token_labels(rec_a["text"], spans_of(rec_a))
        lb = token_labels(rec_b["text"], spans_of(rec_b))
        assert len(la) == len(lb)
        all_a.extend(la)
        all_b.extend(lb)
    categories = ["O"] + LABELS
    kappa, po, pe = cohens_kappa(all_a, all_b, categories)
    return {"n_tokens": len(all_a), "kappa": kappa, "po": po, "pe": pe}


def fleiss_kappa(rows, categories):
    n_items = len(rows)
    n_raters = len(rows[0])
    cat_idx = {c: i for i, c in enumerate(categories)}
    n_cat = len(categories)

    counts = [[0] * n_cat for _ in range(n_items)]
    for i, row in enumerate(rows):
        for val in row:
            counts[i][cat_idx[val]] += 1

    p_j = [0.0] * n_cat
    for i in range(n_items):
        for j in range(n_cat):
            p_j[j] += counts[i][j]
    total = n_items * n_raters
    p_j = [x / total for x in p_j]

    P_i = []
    for i in range(n_items):
        s = sum(c * c for c in counts[i])
        P_i.append((s - n_raters) / (n_raters * (n_raters - 1)))
    P_bar = sum(P_i) / n_items
    P_e = sum(p * p for p in p_j)

    if P_e == 1.0:
        return 1.0, P_bar, P_e
    kappa = (P_bar - P_e) / (1 - P_e)
    return kappa, P_bar, P_e


def main():
    data = load_all()
    valid = {n: valid_idx_for(n, data) for n in ANNOTATORS}
    for n in ANNOTATORS:
        print(f"{n}: {len(valid[n])}/100 придатних записів")

    pairs = list(combinations(ANNOTATORS, 2))

    print("\n" + "=" * 70)
    print("ПОПАРНИЙ SPAN-LEVEL F1")
    print("=" * 70)
    span_results = {"exact": {}, "partial": {}}
    for mode, thr in (("exact", 1.0), ("partial", 0.5)):
        print(f"\n--- {mode.upper()} (IoU>={thr}) ---")
        for a, b in pairs:
            idx_list = common_idx([a, b], data, valid)
            res = pairwise_span_f1(a, b, data, idx_list, thr)
            span_results[mode][f"{a}-{b}"] = res
            o = res["overall"]
            print(f"  {a}-{b} (n={res['n_texts']:3}): "
                  f"P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}  "
                  f"(TP={o['tp']} FP={o['fp']} FN={o['fn']})")

    print("\n" + "=" * 70)
    print("ПОПАРНА TOKEN-LEVEL COHEN'S KAPPA")
    print("=" * 70)
    kappa_results = {}
    for a, b in pairs:
        idx_list = common_idx([a, b], data, valid)
        res = pairwise_token_kappa(a, b, data, idx_list)
        kappa_results[f"{a}-{b}"] = res
        print(f"  {a}-{b} (n_texts={len(idx_list):3}, n_tokens={res['n_tokens']:6}): "
              f"kappa={res['kappa']:.4f}  (po={res['po']:.4f} pe={res['pe']:.4f})")

    avg_kappa = sum(r["kappa"] for r in kappa_results.values()) / len(kappa_results)
    print(f"\nСереднє попарне kappa (6 пар): {avg_kappa:.4f}")

    print("\n" + "=" * 70)
    print("FLEISS' KAPPA (усі 4 анотатори разом, token-level)")
    print("=" * 70)
    idx_all = common_idx(ANNOTATORS, data, valid)
    print(f"Спільних придатних текстів для всіх 4: {len(idx_all)}/100")

    rows = []
    for i in idx_all:
        text = data["A"][i]["text"]
        per_annot_labels = []
        for n in ANNOTATORS:
            per_annot_labels.append(token_labels(text, spans_of(data[n][i])))
        n_toks = len(per_annot_labels[0])
        assert all(len(x) == n_toks for x in per_annot_labels), i
        for t in range(n_toks):
            rows.append([per_annot_labels[a][t] for a in range(4)])

    categories = ["O"] + LABELS
    fk, P_bar, P_e = fleiss_kappa(rows, categories)
    print(f"Токенів (items): {len(rows)}")
    print(f"P_bar (спостережувана згода) = {P_bar:.4f}")
    print(f"P_e (очікувана згода)        = {P_e:.4f}")
    print(f"Fleiss' kappa                = {fk:.4f}")

    print("\nBinary Fleiss' kappa по кожній категорії (лейбл vs решта):")
    for cat in categories:
        bin_rows = [[1 if v == cat else 0 for v in row] for row in rows]
        k, pb, pe = fleiss_kappa(bin_rows, [0, 1])
        n_pos = sum(sum(row) for row in bin_rows)
        print(f"  {cat:12} kappa={k:.4f}  (позначено у {n_pos}/{len(rows)*4} annotator-token оцінках)")

    output = {
        "n_valid_per_annotator": {n: len(valid[n]) for n in ANNOTATORS},
        "span_level_f1": span_results,
        "pairwise_token_kappa": kappa_results,
        "avg_pairwise_kappa": avg_kappa,
        "fleiss_kappa_all4": {"n_common_texts": len(idx_all), "n_tokens": len(rows),
                               "kappa": fk, "P_bar": P_bar, "P_e": P_e},
    }
    with open("agreement_4way_tasteset.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nЗбережено -> agreement_4way_tasteset.json")

    print("\n" + "=" * 70)
    print("ТЕКСТИ З НАЙБІЛЬШОЮ РОЗБІЖНІСТЮ (для якісного огляду)")
    print("=" * 70)

    diffs = []
    for i in range(100):
        present = [n for n in ANNOTATORS if i in valid[n]]
        if len(present) < 2:
            continue
        total_disagreement = 0
        total_spans = 0
        pair_detail = {}
        for a, b in combinations(present, 2):
            sa, sb = spans_of(data[a][i]), spans_of(data[b][i])
            tp, fp, fn, _ = match_spans(sa, sb, iou_threshold=0.5)
            total_disagreement += fp + fn
            pair_detail[f"{a}-{b}"] = {"tp": tp, "fp": fp, "fn": fn}
        for n in present:
            total_spans += len(spans_of(data[n][i]))
        n_pairs = len(present) * (len(present) - 1) // 2
        avg_disagreement = total_disagreement / n_pairs
        if total_disagreement > 0:
            diffs.append({
                "idx": i,
                "n_annotators": len(present),
                "annotators": present,
                "total_disagreement": total_disagreement,
                "avg_disagreement_per_pair": round(avg_disagreement, 3),
                "total_spans_all_annotators": total_spans,
                "pairs": pair_detail,
            })

    diffs.sort(key=lambda d: d["avg_disagreement_per_pair"], reverse=True)
    n_no_diff = sum(1 for i in range(100) if len([n for n in ANNOTATORS if i in valid[n]]) >= 2) - len(diffs)
    print(f"\nТекстів без жодної розбіжності (IoU>=0.5, серед присутніх анотаторів): {n_no_diff}/100")
    print(f"Текстів з >=1 розбіжністю: {len(diffs)}/100\n")
    print("Топ-15 найбільш розбіжних текстів (за середньою розбіжністю на пару):")
    for d in diffs[:15]:
        pairs_str = ", ".join(f"{p}:{v['fp']}+{v['fn']}" for p, v in d["pairs"].items())
        print(f"  text[{d['idx']:3}] avg={d['avg_disagreement_per_pair']:.2f} "
              f"(annotators={''.join(d['annotators'])})  [{pairs_str}]")

    with open("agreement_diffs_4way_tasteset.json", "w", encoding="utf-8") as f:
        json.dump(diffs, f, ensure_ascii=False, indent=2)
    print("\nПовний список розбіжностей збережено у agreement_diffs_4way_tasteset.json")


if __name__ == "__main__":
    main()
