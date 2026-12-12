"""
Аджудикація золотого стандарту TASTEset з 4 повністю незалежних сліпих
LLM-анотаторів (A/B/C=ChatGPT/D=Gemini) -- на відміну від OFF-версії
(adjudicate_gold_4way.py), тут НЕМАЄ попередньо звіреної пари "AB" як єдиного
довіреного джерела: для TASTEset усі чотири джерела симетричні й незалежні
(жодна пара не проходила окремої ручної 2-way аджудикації), тож алгоритм тут
-- узагальнення на 4 РІВНОПРАВНИХ джерела одразу, а не 3 (AB+C+D) як в OFF.
Так само немає PAREN_FIT/MANUAL_OVERRIDES (OFF-специфічні, підтверджені
вручну по конкретних текстах OFF-корпусу після читання контексту) -- для
TASTEset їх ніхто ще не збирав; натомість конфліктні кластери, що не
вирішуються ні голосуванням, ні словниковим тайбрейком, потрапляють у
tie_break_by_alpha_order (рахуються окремо в stats) для майбутнього ручного
огляду, якщо їх виявиться багато.

Алгоритм:
1. Усі спани від усіх 4 джерел кластеризуються union-find за перетином
   діапазону символів (transitively), незалежно від label (union_find_clusters
   з adjudicate_gold.py).
2. У кожному кластері:
   - Один-єдине джерело в кластері -- приймається як є (singleton, реальна
     розмітка одного анотатора, не вигадана).
   - 2+ джерела:
     a. Голосування за LABEL: кожне джерело "голосує" за свій пріоритетний
        label у кластері (PRIORITY, якщо джерело дало декілька спанів різних
        labels у кластері); перемагає label з більшістю голосів-джерел, при
        рівності -- PRIORITY (DISCLAIMER > NEGATION > ALLERGEN > ADDITIVE).
        Той самий принцип, що й adjudicate_gold_4way.py (OFF), і з тим самим
        обґрунтуванням: підрахунок НЕЗАЛЕЖНИХ джерел, а не сирий PRIORITY,
        бо PRIORITY напряму дав би DISCLAIMER автоматичну перемогу навіть
        проти 3 джерел, що незалежно погодились на ALLERGEN.
     b. Серед джерел, що підтримали переможний label: якщо 2+ джерела
        запропонували symbol-в-symbol ІДЕНТИЧНИЙ набір спанів (та сама форма
        поділу/меж) -- приймається ця форма-більшість (вирішує "шумну межу"
        без словника, як DISCLAIMER/NEGATION, що не мають контрольованого
        словника для тайбрейку).
     c. Інакше -- словниковий тайбрейк (score: exact-match з ALLERGEN_TERMS/
        ADDITIVE_TERMS переважає; довший збіг кращий; дрібніший поділ
        кращий; менша сумарна довжина кращa). При остаточній нічиї (жоден
        варіант не має словникової переваги) -- перевага джерелу за
        алфавітом (A<B<C<D), суто для детермінованості: жодне з 4 джерел не
        має апріорного пріоритету одне над одним (на відміну від OFF, де AB
        вже була звіреною парою) -- це фіксується в stats
        (tie_break_alpha_order_count) для можливого майбутнього ручного
        review, якщо таких випадків набереться багато.
3. Той самий фільтр хибних ALLERGEN (EXCLUDE_BEFORE -- "cocoa butter" не
   молочний продукт тощо), що й у OFF-версії -- лінгвістичне правило, не
   специфічне для OFF-корпусу, застосовне й до рецептів TASTEset.
4. Фінальне вирішення перетинів -- PRIORITY, жадібний відбір
   найдовших/найпріоритетніших спанів (ідентично adjudicate_gold.py, крок F).

Usage:
    python adjudicate_gold_4way_tasteset.py
"""

import json
import sys
import os
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from adjudicate_gold import (  # noqa: E402
    PRIORITY,
    exact_term_match,
    union_find_clusters,
)
from adjudicate_gold_4way import is_excluded_false_positive  # noqa: E402

ANNOTATORS = ["A", "B", "C", "D"]
FILES = {
    "A": "blind_annotations_A_tasteset.json",
    "B": "blind_annotations_B_tasteset.json",
    "C": "blind_annotations_C_tasteset_clean.json",
    "D": "blind_annotations_D_tasteset_clean.json",
}


def score(group):
    n_matches = 0
    matched_chars = 0
    for s, e, label, text in group:
        m = exact_term_match(text[s:e], label)
        if m:
            n_matches += 1
            matched_chars += m
    total_chars = sum(e - s for s, e, label, text in group)
    return (n_matches, matched_chars, len(group), -total_chars)


def resolve_cluster(cluster_spans, text, stats):
    """cluster_spans: список (source, s, e, label). Повертає список
    прийнятих (s, e, label) для цього кластеру."""
    by_source = {}
    for source, s, e, label in cluster_spans:
        by_source.setdefault(source, []).append((s, e, label))

    if len(by_source) == 1:
        return list(next(iter(by_source.values())))

    label_of_source = {src: max(group, key=lambda sp: PRIORITY[sp[2]])[2] for src, group in by_source.items()}
    n_sources_by_label = Counter(label_of_source.values())
    winning_label = max(
        n_sources_by_label,
        key=lambda l: (n_sources_by_label[l], PRIORITY[l]),
    )
    by_source = {
        src: group for src, group in by_source.items()
        if label_of_source[src] == winning_label
    }
    if len(by_source) == 1:
        return list(next(iter(by_source.values())))

    shape_counts = Counter(frozenset(group) for group in by_source.values())
    max_count = max(shape_counts.values())
    if max_count >= 2:
        top_shapes = [shape for shape, c in shape_counts.items() if c == max_count]
        if len(top_shapes) == 1:
            return list(top_shapes[0])
        candidate_groups = {f"shape{i}": list(shape) for i, shape in enumerate(top_shapes)}
    else:
        candidate_groups = by_source

    best_key, best_group, best_score = None, None, None
    for key, group in sorted(candidate_groups.items()):  # алфавітний порядок для детермінованого тайбрейку
        scored_group = [(s, e, l, text) for s, e, l in group]
        sc = score(scored_group)
        if best_score is None or sc > best_score:
            best_score, best_group, best_key = sc, group, key
    if len(candidate_groups) > 1 and all(
        score([(s, e, l, text) for s, e, l in g]) == best_score for g in candidate_groups.values()
    ):
        stats["tie_break_alpha_order_count"] += 1
    return best_group


def main():
    with open("blind_sample_texts_tasteset.json", encoding="utf-8") as f:
        texts = json.load(f)
    data = {name: json.load(open(path, encoding="utf-8")) for name, path in FILES.items()}
    for name, recs in data.items():
        assert len(recs) == 100, f"{name}: {len(recs)} != 100"

    gold_records = []
    stats = {
        "singleton_by_source": {n: 0 for n in ANNOTATORS},
        "multi_source_clusters": 0,
        "tie_break_alpha_order_count": 0,
        "n_excluded_false_positives": 0,
        "n_entities_all4_or_majority": 0,
    }
    n_by_source_raw = {n: sum(len(r["label"]) for r in data[n]) for n in ANNOTATORS}

    for idx in range(100):
        text = texts[idx]

        items = []  # (s, e, source, label)
        for n in ANNOTATORS:
            for s, e, l in data[n][idx]["label"]:
                items.append((s, e, n, l))

        accepted = []
        if items:
            clusters = union_find_clusters(items)
            for cluster_idx_list in clusters:
                cluster_spans = [
                    (items[i][2], items[i][0], items[i][1], items[i][3])
                    for i in cluster_idx_list
                ]
                sources_here = {c[0] for c in cluster_spans}
                if len(sources_here) == 1:
                    src = next(iter(sources_here))
                    stats["singleton_by_source"][src] += len(cluster_spans)
                else:
                    stats["multi_source_clusters"] += 1
                    if len(sources_here) >= 3:
                        stats["n_entities_all4_or_majority"] += 1
                winners = resolve_cluster(cluster_spans, text, stats)
                for s, e, l in winners:
                    accepted.append((s, e, l))

        n_before = len(accepted)
        accepted = [
            (s, e, l) for s, e, l in accepted
            if not is_excluded_false_positive(text, s, e, l)
        ]
        stats["n_excluded_false_positives"] += n_before - len(accepted)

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

    with open("gold_4way_tasteset.json", "w", encoding="utf-8") as f:
        json.dump(gold_records, f, ensure_ascii=False, indent=2)

    n_gold_entities = sum(len(r["label"]) for r in gold_records)
    print("=" * 70)
    print("4-WAY АДЖУДИКАЦІЯ TASTESET ЗАВЕРШЕНА (A/B/C/D, рівноправні джерела)")
    print("=" * 70)
    print("Сирих сутностей на джерело:")
    for n in ANNOTATORS:
        print(f"  {n}: {n_by_source_raw[n]}")
    print(f"\nSingleton-кластери (лише одне джерело помітило сутність):")
    for src, n in stats["singleton_by_source"].items():
        print(f"  {src}: {n}")
    print(f"\nБагатоджерельні кластери (2+ джерел, потребували вирішення): "
          f"{stats['multi_source_clusters']}")
    print(f"  З них підтримані 3+ джерелами: {stats['n_entities_all4_or_majority']}")
    print(f"\nОстаточна нічия -> алфавітний тайбрейк (A<B<C<D): "
          f"{stats['tie_break_alpha_order_count']} (кандидати для майбутнього ручного review)")
    print(f"\nВідфільтровано хибних ALLERGEN (EXCLUDE_BEFORE, напр. 'cocoa "
          f"butter'->'butter'): {stats['n_excluded_false_positives']}")
    print(f"\nСутностей у gold_4way_tasteset.json: {n_gold_entities}")
    print("\nЗбережено -> gold_4way_tasteset.json")


if __name__ == "__main__":
    main()
