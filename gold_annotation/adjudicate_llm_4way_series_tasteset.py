"""
4-way аджудикація повного корпусу TASTEset (1000 записів) з чотирьох
незалежних LLM-анотаторів agent1..agent4 (resolve_annotation_series_tasteset.py
-> data/TASTEset/TASTEset.llm_annotated_agent{1,2,3,4}.jsonl). Той самий
алгоритм, що й у adjudicate_gold_4way_tasteset.py (пілот, 100 записів,
A/B/C/D) -- узагальнення на весь корпус: union-find кластеризація спанів,
голосування за LABEL за кількістю НЕЗАЛЕЖНИХ джерел (не raw PRIORITY),
форма-більшість або словниковий тайбрейк усередині кластера, фільтр хибних
ALLERGEN (EXCLUDE_BEFORE), жадібне вирішення перетинів за PRIORITY.

Це LLM-only "срібний" (silver) шар -- НЕ заміна людської розмітки. У
build_golden_tasteset.py цей файл використовується лише для записів, які не
покриті жодним annotator-людиною (gold_annotation/tasteset_full_series/*.jsonl
doccano-експорти), і позначається в підсумковому golden-файлі як
source="llm_4way" (на відміну від "human:*") -- та сама обачність, що й
попередній OFF-семпл silver_annotation_caveat.

Usage:
    python adjudicate_llm_4way_series_tasteset.py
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

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data", "TASTEset")
AGENTS = ["agent1", "agent2", "agent3", "agent4"]
OUT_PATH = os.path.join(DATA_DIR, "TASTEset.llm_4way_adjudicated.jsonl")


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
    for key, group in sorted(candidate_groups.items()):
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
    data = {}
    for agent in AGENTS:
        path = os.path.join(DATA_DIR, f"TASTEset.llm_annotated_{agent}.jsonl")
        with open(path, encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh]
        data[agent] = {r["idx"]: r for r in recs}

    n_records = len(data[AGENTS[0]])
    for agent in AGENTS:
        assert len(data[agent]) == n_records, f"{agent}: {len(data[agent])} != {n_records}"

    stats = {
        "singleton_by_source": {a: 0 for a in AGENTS},
        "multi_source_clusters": 0,
        "tie_break_alpha_order_count": 0,
        "n_excluded_false_positives": 0,
        "n_entities_3plus_sources": 0,
    }
    n_by_source_raw = {a: sum(len(r["label"] or []) for r in data[a].values()) for a in AGENTS}

    out_records = []
    for idx in range(n_records):
        text = data[AGENTS[0]][idx]["text"]

        items = []  # (s, e, source, label)
        for agent in AGENTS:
            rec = data[agent][idx]
            for s, e, l in (rec["label"] or []):
                items.append((s, e, agent, l))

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
                        stats["n_entities_3plus_sources"] += 1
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

        out_records.append({"idx": idx, "text": text, "label": [[s, e, l] for s, e, l in final]})

    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        for r in out_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_gold_entities = sum(len(r["label"]) for r in out_records)
    print("=" * 70)
    print(f"4-WAY LLM-АДЖУДИКАЦІЯ ПОВНОГО КОРПУСУ TASTESET ЗАВЕРШЕНА ({n_records} записів)")
    print("=" * 70)
    print("Сирих сутностей на джерело:")
    for a in AGENTS:
        print(f"  {a}: {n_by_source_raw[a]}")
    print("\nSingleton-кластери (лише одне джерело помітило сутність):")
    for src, n in stats["singleton_by_source"].items():
        print(f"  {src}: {n}")
    print(f"\nБагатоджерельні кластери (2+ джерел, потребували вирішення): "
          f"{stats['multi_source_clusters']}")
    print(f"  З них підтримані 3+ джерелами: {stats['n_entities_3plus_sources']}")
    print(f"\nОстаточна нічия -> алфавітний тайбрейк: "
          f"{stats['tie_break_alpha_order_count']} (кандидати для майбутнього ручного review)")
    print(f"\nВідфільтровано хибних ALLERGEN (EXCLUDE_BEFORE): "
          f"{stats['n_excluded_false_positives']}")
    print(f"\nСутностей у {os.path.basename(OUT_PATH)}: {n_gold_entities}")
    print(f"\nЗбережено -> {OUT_PATH}")


if __name__ == "__main__":
    main()
