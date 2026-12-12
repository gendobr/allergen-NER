"""
Аджудикація золотого стандарту (Крок 4 плану Phase 1) — об'єднує сліпі
розмітки A і B (blind_annotations_A.json / blind_annotations_B.json) в один
adjudicated_gold.json.

Алгоритм:
1. Для кожного тексту зіставляємо спани A і B (IoU>=0.5, той самий label) —
   логіка match_spans ідентична agreement_analysis.py (імпортуємо звідти).
   Збіги приймаються в gold автоматично (беремо ширший з двох спанів; при
   рівній довжині — спан A).
2. Незбіговні (unmatched) спани підлягають аджудикації:
   a) Спани, що є дужковим уточненням джерела алергену з тим самим
      "сімейством" алергену, що й щойно згаданий термін перед дужкою
      (напр. "Whey Powder (Milk)", "Lactose (milk)", "Soy Lecithin (Soy)")
      — приймаються автоматично за вирішеним правилом (варіант B: окремі
      спани). Список підтверджено вручну читанням контексту, а не лише
      регулярним виразом — див. PAREN_FIT нижче.
   b) Кілька спеціальних випадків, які структурно виходять за межі (a), але
      є прямим аналогом того самого принципу (назва добавки, а не алергену,
      з дужковим уточненням джерела алергену: "Lecithin (Soy)",
      "Lecithins (SOYA)"; або назва-псевдонім з дужковим поясненням:
      "REBA (STEVIA LEAF SWEETENER)") — вирішені вручну, MANUAL_OVERRIDES.
   c) Усі інші незбіговні спани — вирішуються по кластерах перетину
      (union-find за діапазоном символів). Якщо в кластері є кандидати від
      обох анотаторів (конфлікт меж), перевага надається варіанту, чий
      текст точно збігається з довшим/специфічнішим терміном з
      контрольованого словника проєкту (ALLERGEN_TERMS/ADDITIVE_TERMS з
      annotate_openfoodfacts.py) — це операціоналізує правило guidelines
      3.1 "мінімальний завершений фрагмент" / "складені назви лишайте
      цілісними" через наявний словник проєкту як орієнтир. Якщо жоден
      варіант не збігається зі словником — перевага мінімальному
      (найкоротшому) варіанту. Якщо в кластері кандидати лише з одного
      боку (інший анотатор взагалі не помітив сутність) — приймається як є
      (це реальна, а не вигадана розмітка одного з двох анотаторів).
3. Фінальне вирішення перетинів між усіма прийнятими спанами (matched +
   paren-fit + overrides + resolved clusters) — той самий пріоритет, що і в
   annotate_openfoodfacts.annotate(): DISCLAIMER > NEGATION > ALLERGEN >
   ADDITIVE, жадібний відбір найдовших/найпріоритетніших спанів.

Usage:
    python adjudicate_gold.py
"""

import json
import re
import sys

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # agreement_analysis.py (тут же)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # annotate_openfoodfacts.py (на рівень вище)

from agreement_analysis import load, spans_of, match_spans  # noqa: E402
from annotate_openfoodfacts import ALLERGEN_TERMS, ADDITIVE_TERMS  # noqa: E402

PRIORITY = {"DISCLAIMER": 3, "NEGATION": 2, "ALLERGEN": 1, "ADDITIVE": 0}

ALLERGEN_TERMS_FLAT = sorted(
    {t.lower() for terms in ALLERGEN_TERMS.values() for t in terms}, key=len, reverse=True
)
ADDITIVE_TERMS_FLAT = sorted({t.lower() for t in ADDITIVE_TERMS}, key=len, reverse=True)


# ---------------------------------------------------------------------------
# 1. Спани "дужкове уточнення джерела алергену тієї ж родини" — підтверджено
#    вручну читанням контексту (idx, who, start, end) з blind_annotations_*.
#    Формат: (idx, who, start, end) — це той самий (start,end) span, що і в
#    відповідному blind_annotations_{A,B}.json записі.
# ---------------------------------------------------------------------------
PAREN_FIT = {
    (11, "B", 346, 350), (18, "B", 173, 177), (19, "B", 356, 360),
    (30, "B", 397, 401), (38, "B", 9, 13), (58, "B", 134, 138),
    (60, "B", 361, 370), (60, "B", 430, 434), (62, "B", 186, 190),
    (65, "B", 255, 259), (80, "B", 195, 199), (83, "B", 122, 126),
    (84, "B", 121, 125), (86, "B", 408, 412), (96, "B", 281, 285),
    (99, "B", 102, 106), (99, "B", 321, 325),
    # reclassified after fixing family-detection bugs (same-family confirmed
    # manually): almond butter (almonds), butteroil (MILK), gluten (wheat)
    (16, "B", 118, 125), (93, "B", 143, 150), (96, "B", 321, 325),
    (99, "B", 433, 438),
}

# ---------------------------------------------------------------------------
# 2. Спеціальні випадки поза межами (1) — вирішені індивідуально читанням
#    тексту. Формат: idx -> список нових gold-спанів [s, e, "LABEL"], та
#    список (who, s, e) спанів з A/B, які ці нові спани заміщують (щоб не
#    потрапили в загальний пул кластеризації і не продублювались).
# ---------------------------------------------------------------------------
MANUAL_OVERRIDES = {
    # "Lecithin (Soy)" — B змерджував назву добавки (Lecithin) і дужкове
    # уточнення джерела алергену (Soy) в один ALLERGEN-спан. Guidelines
    # addendum п.3 вже вимагає розділяти E-номер+назву на 2 сутності; тут
    # застосовуємо той самий принцип: Lecithin = ADDITIVE (сама добавка),
    # Soy = ALLERGEN (дужкове уточнення джерела) — окремими спанами, як у
    # варіанті A.
    1: {
        "replace": [("A", 86, 94, "ADDITIVE"), ("A", 96, 99, "ALLERGEN"),
                    ("B", 86, 100, "ALLERGEN")],
        "add": [(86, 94, "ADDITIVE"), (96, 99, "ALLERGEN")],
    },
    95: {
        "replace": [("A", 49, 58, "ADDITIVE"), ("A", 60, 64, "ALLERGEN"),
                    ("B", 49, 65, "ALLERGEN")],
        "add": [(49, 58, "ADDITIVE"), (60, 64, "ALLERGEN")],
    },
    # "REBA (STEVIA LEAF SWEETENER)" — ані варіант A (один злитий спан), ані
    # варіант B (лише "REBA") не є оптимальним: це торгова назва підсолоджу-
    # вача з дужковим поясненням родової назви — застосовуємо ту саму логіку
    # "2 сутності", що й для E-номер+хімічна назва (addendum п.3).
    12: {
        "replace": [("A", 272, 300, "ADDITIVE"), ("B", 272, 276, "ADDITIVE")],
        "add": [(272, 276, "ADDITIVE"), (278, 299, "ADDITIVE")],
    },
}


def exact_term_match(span_text, label):
    """Повертає довжину найдовшого терміна словника, що точно збігається зі
    span_text (з точністю до фінальної 's' для множини), або 0."""
    st = span_text.lower().strip()
    terms = ALLERGEN_TERMS_FLAT if label == "ALLERGEN" else (
        ADDITIVE_TERMS_FLAT if label == "ADDITIVE" else []
    )
    for cand in (st, st[:-1] if st.endswith("s") else None):
        if cand and cand in terms:
            return len(cand)
    return 0


def union_find_clusters(items):
    """items: list of (start, end, ...). Повертає список кластерів (списків
    індексів items), де елементи попарно перетинаються (transitively)."""
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            si, ei = items[i][0], items[i][1]
            sj, ej = items[j][0], items[j][1]
            if si < ej and sj < ei:  # перетин діапазонів
                union(i, j)

    clusters = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)
    return list(clusters.values())


def resolve_cluster_with_text(cluster_spans, text):
    """cluster_spans: список (who, s, e, label). Повертає список прийнятих
    (s, e, label) для цього кластеру перетину."""
    by_who = {}
    for who, s, e, label in cluster_spans:
        by_who.setdefault(who, []).append((s, e, label))

    if len(by_who) == 1:
        return list(next(iter(by_who.values())))

    def score(group):
        n_matches = 0
        matched_chars = 0
        for s, e, label in group:
            m = exact_term_match(text[s:e], label)
            if m:
                n_matches += 1
                matched_chars += m
        total_chars = sum(e - s for s, e, label in group)
        # більше збігів зі словником краще; довші збіги кращі; більше
        # спанів (дрібніший, мінімальний поділ) краще; менша сумарна
        # довжина краще (мінімальний фрагмент) — саме в цьому порядку.
        return (n_matches, matched_chars, len(group), -total_chars)

    best_who, best_group, best_score = None, None, None
    for who, group in by_who.items():
        sc = score(group)
        if best_score is None or sc > best_score or (
            sc == best_score and who == "A"
        ):
            best_score, best_group, best_who = sc, group, who
    return best_group


def main():
    data_a = load("blind_annotations_A.json")
    data_b = load("blind_annotations_B.json")
    assert len(data_a) == len(data_b) == 100

    gold_records = []

    stats = {
        "total_unmatched_allergen": 0,
        "paren_fit_count": 0,
        "manual_override_count": 0,
        "cluster_conflict_count": 0,
        "cluster_singleside_count": 0,
        "total_unmatched_additive": 0,
        "total_unmatched_negation": 0,
    }

    for idx, (ra, rb) in enumerate(zip(data_a, data_b)):
        assert ra["text"] == rb["text"]
        text = ra["text"]
        sa = spans_of(ra)
        sb = spans_of(rb)

        pairs, a_un_idx, b_un_idx = None, None, None
        # match_spans повертає (tp, fp, fn, matched_pairs) — реюзаємо саме
        # matched_pairs, а unmatched рахуємо самі (індекси, яких немає серед
        # matched).
        tp, fp, fn, matched_pairs = match_spans(sa, sb, iou_threshold=0.5)
        matched_a_idx = {i for i, j in matched_pairs}
        matched_b_idx = {j for i, j in matched_pairs}
        a_un_idx = [i for i in range(len(sa)) if i not in matched_a_idx]
        b_un_idx = [j for j in range(len(sb)) if j not in matched_b_idx]

        accepted = []  # (s, e, label)

        # --- крок A: збіги -> ширший спан ---
        for i, j in matched_pairs:
            sA, eA, lA = sa[i]
            sB, eB, lB = sb[j]
            assert lA == lB
            if (eA - sA) >= (eB - sB):
                accepted.append((sA, eA, lA))
            else:
                accepted.append((sB, eB, lB))

        # --- крок B: незбіговні спани -> пул для аджудикації ---
        unmatched_pool = []
        for i in a_un_idx:
            s, e, l = sa[i]
            unmatched_pool.append(("A", s, e, l))
        for j in b_un_idx:
            s, e, l = sb[j]
            unmatched_pool.append(("B", s, e, l))

        for who, s, e, l in unmatched_pool:
            if l == "ALLERGEN":
                stats["total_unmatched_allergen"] += 1
            elif l == "ADDITIVE":
                stats["total_unmatched_additive"] += 1
            elif l == "NEGATION":
                stats["total_unmatched_negation"] += 1

        # --- крок C: PAREN_FIT ---
        remaining = []
        for who, s, e, l in unmatched_pool:
            key = (idx, who, s, e)
            if key in PAREN_FIT and l == "ALLERGEN":
                accepted.append((s, e, l))
                stats["paren_fit_count"] += 1
            else:
                remaining.append((who, s, e, l))

        # --- крок D: MANUAL_OVERRIDES ---
        if idx in MANUAL_OVERRIDES:
            ov = MANUAL_OVERRIDES[idx]
            replace_set = set(ov["replace"])
            new_remaining = []
            removed_any = False
            for who, s, e, l in remaining:
                if (who, s, e, l) in replace_set:
                    removed_any = True
                    continue
                new_remaining.append((who, s, e, l))
            remaining = new_remaining
            for s, e, l in ov["add"]:
                accepted.append((s, e, l))
            stats["manual_override_count"] += len(ov["add"])

        # --- крок E: кластеризація решти за перетином діапазонів ---
        if remaining:
            items = [(s, e, who, l) for who, s, e, l in remaining]
            clusters = union_find_clusters(items)
            for cluster_idx_list in clusters:
                cluster_spans = [
                    (items[i][2], items[i][0], items[i][1], items[i][3])
                    for i in cluster_idx_list
                ]
                whos = {c[0] for c in cluster_spans}
                if len(whos) == 1:
                    stats["cluster_singleside_count"] += len(cluster_spans)
                else:
                    stats["cluster_conflict_count"] += 1
                winners = resolve_cluster_with_text(cluster_spans, text)
                for s, e, l in winners:
                    accepted.append((s, e, l))

        # --- крок F: фінальне вирішення перетинів (пріоритет, як у
        #     annotate_openfoodfacts.annotate()) ---
        accepted.sort(key=lambda c: (-PRIORITY[c[2]], -(c[1] - c[0]), c[0]))
        final = []
        occupied = []
        for s, e, l in accepted:
            if any(s < oe and e > os_ for os_, oe in occupied):
                continue
            final.append((s, e, l))
            occupied.append((s, e))
        final.sort(key=lambda c: c[0])

        gold_records.append({"text": text, "label": [[s, e, l] for s, e, l in final]})

    with open("adjudicated_gold.json", "w", encoding="utf-8") as f:
        json.dump(gold_records, f, ensure_ascii=False, indent=2)

    n_allergen = stats["total_unmatched_allergen"]
    n_fit = stats["paren_fit_count"]
    print("=" * 70)
    print("АДЖУДИКАЦІЯ ЗАВЕРШЕНА")
    print("=" * 70)
    print(f"Незбіговних ALLERGEN-спанів (A vs B, IoU>=0.5): {n_allergen}")
    print(f"  З них дужковий патерн (та сама родина алергену): {n_fit} "
          f"({n_fit / n_allergen:.1%})")
    print(f"  Ручні винятки (MANUAL_OVERRIDES, окремі спани): "
          f"{stats['manual_override_count']}")
    print(f"  Вирішено кластеризацією, конфлікт меж A/B: "
          f"{stats['cluster_conflict_count']} кластерів")
    print(f"  Вирішено кластеризацією, лише одна сторона (прийнято як є): "
          f"{stats['cluster_singleside_count']} спанів")
    print(f"Незбіговних ADDITIVE-спанів: {stats['total_unmatched_additive']}")
    print(f"Незбіговних NEGATION-спанів: {stats['total_unmatched_negation']}")
    n_gold_entities = sum(len(r["label"]) for r in gold_records)
    print(f"\nВсього сутностей у adjudicated_gold.json: {n_gold_entities}")
    print("Збережено -> adjudicated_gold.json")


if __name__ == "__main__":
    main()
