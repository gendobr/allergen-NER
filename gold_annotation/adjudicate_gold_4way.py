"""
Розширення аджудикації gold-стандарту з 2 анотаторів (A/B, adjudicate_gold.py)
на 4: замість перерозв'язування вже підтверджених A/B-конфліктів (PAREN_FIT,
MANUAL_OVERRIDES у adjudicate_gold.py) з нуля, adjudicated_gold.json (A+B,
вже вручну звірений) використовується як ОДНЕ довірене джерело "AB", а C і D
додаються як два додаткові незалежні джерела. Це уникає повторного ручного
розбору вже вирішених випадків і фокусує аджудикацію лише на новій
інформації від C/D.

Джерела на текст: AB (adjudicated_gold.json, завжди), C (blind_annotations_
C_clean.json, відсутнє для 6/100 текстів через _excluded), D
(blind_annotations_D_clean.json, завжди).

Алгоритм (генералізація adjudicate_gold.py з 2 на N джерел):
1. Усі спани від усіх присутніх джерел для тексту кластеризуються union-find
   за перетином діапазону символів (транзитивно), незалежно від label.
2. У кожному кластері:
   - Якщо кластер містить спани лише від ОДНОГО джерела (інші джерела
     взагалі не помітили нічого в цьому діапазоні) -- приймається як є
     (реальна розмітка одного джерела, не вигадана; той самий принцип, що
     і в adjudicate_gold.py, крок E, "cluster_singleside").
   - Якщо кластер містить спани від 2+ джерел -- для кожного джерела
     рахується "групова оцінка" (resolve_cluster_with_text.score з
     adjudicate_gold.py: збіг з контрольованим словником ALLERGEN_TERMS/
     ADDITIVE_TERMS переважає; серед збігів кращий довший і дрібніший
     поділ). Перемагає група з найкращою оцінкою; при рівній оцінці --
     довіра джерелу за рангом AB > C > D (AB вже є звіреним консенсусом
     двох анотаторів, тому має пріоритет на нічиїй, як у оригіналі
     "at tie prefer A").
3. Фінальне вирішення перетинів між усіма прийнятими спанами -- той самий
   пріоритет DISCLAIMER > NEGATION > ALLERGEN > ADDITIVE, жадібний відбір
   найдовших спанів (ідентично adjudicate_gold.py, крок F).

Usage:
    python adjudicate_gold_4way.py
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
from annotate_openfoodfacts import EXCLUDE_BEFORE, _word_before  # noqa: E402

TRUST_RANK = {"AB": 0, "C": 1, "D": 2}


def is_excluded_false_positive(text, s, e, label):
    """Той самий фільтр, що й у annotate_openfoodfacts._allergen_candidates:
    "butter"/"cream"/"milk"/"curd" одразу після "cocoa"/"coconut"/"soy" тощо
    -- не той алерген (напр. "cocoa butter" не молочний продукт). Потрібен
    тут окремо, бо C і D (сліпі анотатори без доступу до цього словника
    проєкту) систематично не застосовували це правило: аудит gold_4way.json
    виявив 21 такий хибний ALLERGEN-спан (переважно "cocoa butter" ->
    'butter' як singleton-кластер від C/D, що нічим не перекривався і тому
    проходив без перевірки)."""
    if label != "ALLERGEN":
        return False
    span_text = text[s:e].lower().strip()
    for term, excl_before in EXCLUDE_BEFORE.items():
        if span_text == term or span_text == term + "s":
            if _word_before(text, s) in excl_before:
                return True
    return False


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


def resolve_cluster(cluster_spans, text):
    """cluster_spans: список (source, s, e, label). Повертає список
    прийнятих (s, e, label) для цього кластеру.

    Спершу перевіряється точна більшість форми (2+ джерела запропонували
    symbol-в-symbol однаковий набір спанів) -- це коректно вирішує "шумну
    межу" (напр. DISCLAIMER з/без кінцевої крапки чи коми), де словниковий
    тайбрейк (score) невірно тягне до коротшого варіанту навіть коли
    довший є правильним консенсусом більшості (DISCLAIMER/NEGATION не
    мають контрольованого словника, тому score на них завжди дає нічию і
    падає на "-total_chars", штучно віддаючи перевагу коротшому). Лише
    коли єдиної форми-більшості немає (усі джерела запропонували різні
    діапазони/поділи -- напр. одне джерело зливає "Lecithin (Soy)" в один
    спан, інше ділить на 2) -- вирішується словниковим тайбрейком
    (resolve_cluster_with_text.score з adjudicate_gold.py), який
    операціоналізує guidelines-правило "мінімальний завершений фрагмент /
    складені назви лишайте цілісними" через ALLERGEN_TERMS/ADDITIVE_TERMS.
    """
    by_source = {}
    for source, s, e, label in cluster_spans:
        by_source.setdefault(source, []).append((s, e, label))

    if len(by_source) == 1:
        return list(next(iter(by_source.values())))

    # Коли джерела розходяться в ЛЕЙБЛІ для одного діапазону (не лише в
    # межах), перевага label-групі надається за кількістю НЕЗАЛЕЖНИХ джерел,
    # що її підтримують (справжня більшість голосів) -- і лише при рівній
    # кількості джерел вирішує PRIORITY (DISCLAIMER > NEGATION > ALLERGEN >
    # ADDITIVE, той самий PRIORITY, що фінальний крок вирішення перетинів
    # використовує для перетинів між уже прийнятими спанами).
    #
    # Чому не можна покладатись лише на PRIORITY напряму (перша версія
    # цього фіксу): DISCLAIMER для exact_term_match завжди дає score=0
    # (немає контрольованого словника дисклеймерів), тож пряме порівняння
    # PRIORITY-спершу змушувало 1 джерело з (можливо помилковою) DISCLAIMER-
    # розміткою автоматично перемагати 2 джерела, що незалежно й узгоджено
    # тегували текст окремими ALLERGEN-спанами (напр. "CONTAINS MILK AND
    # SOY" -- визначена заява про наявність, а не "may contain"/cross-
    # contamination попередження -- AB і C обидва тегують MILK/SOY окремо
    # як ALLERGEN, це відповідає власній конвенції газетира
    # (DISCLAIMER_PATTERNS в annotate_openfoodfacts.py навмисно НЕ включає
    # "contains X", лише "may contain"/"produced in a facility that
    # also..."/negation-звороти); лише 1 джерело (D) помилково розширило
    # DISCLAIMER на цю декларативну фразу). Підрахунок джерел як первинний
    # критерій коректно тримає цей випадок як ALLERGEN (2 джерела проти 1),
    # і водночас все ще виправляє протилежний випадок (idx=80/93/99, де 2
    # джерела справді погоджуються на DISCLAIMER, а 1 джерело дробить той
    # самий діапазон на окремі ALLERGEN-спани -- там DISCLAIMER виграє вже
    # за кількістю джерел, без потреби у PRIORITY-тайбрейку).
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
        # нічия навіть по кількості джерел -- впадаємо у словниковий
        # тайбрейк нижче, порівнюючи ці top_shapes як групи-кандидати
        candidate_groups = {f"shape{i}": list(shape) for i, shape in enumerate(top_shapes)}
    else:
        candidate_groups = by_source

    best_key, best_group, best_score = None, None, None
    for key, group in candidate_groups.items():
        scored_group = [(s, e, l, text) for s, e, l in group]
        sc = score(scored_group)
        rank = TRUST_RANK.get(key, 99)
        if (best_score is None or sc > best_score
                or (sc == best_score and rank < TRUST_RANK.get(best_key, 99))):
            best_score, best_group, best_key = sc, group, key
    return best_group


def main():
    with open("adjudicated_gold.json", encoding="utf-8") as f:
        gold_ab = json.load(f)
    with open("blind_annotations_C_clean.json", encoding="utf-8") as f:
        data_c = json.load(f)
    with open("blind_annotations_D_clean.json", encoding="utf-8") as f:
        data_d = json.load(f)
    with open("blind_sample_texts.json", encoding="utf-8") as f:
        texts = json.load(f)

    assert len(gold_ab) == len(data_c) == len(data_d) == len(texts) == 100

    gold_records = []
    stats = {
        "singleton_by_source": {"AB": 0, "C": 0, "D": 0},
        "multi_source_clusters": 0,
        "multi_source_conflicts_resolved_by": {"AB": 0, "C": 0, "D": 0},
        "n_texts_c_excluded": 0,
        "n_entities_from_ab_only_clusters": 0,
        "n_entities_added_beyond_ab": 0,
        "n_excluded_false_positives": 0,
    }

    for idx in range(100):
        text = texts[idx]
        assert gold_ab[idx]["text"] == text
        assert data_d[idx]["text"] == text

        c_excluded = data_c[idx].get("_excluded", False)
        if c_excluded:
            stats["n_texts_c_excluded"] += 1
        else:
            assert data_c[idx]["text"] == text

        items = []  # (s, e, source, label) -- union_find_clusters needs items[i][0]/[1]
        for s, e, l in gold_ab[idx]["label"]:
            items.append((s, e, "AB", l))
        if not c_excluded:
            for s, e, l in data_c[idx]["label"]:
                items.append((s, e, "C", l))
        for s, e, l in data_d[idx]["label"]:
            items.append((s, e, "D", l))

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
                winners = resolve_cluster(cluster_spans, text)
                for s, e, l in winners:
                    accepted.append((s, e, l))

        # фінальне вирішення перетинів, як у adjudicate_gold.py крок F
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

        ab_set = {(s, e, l) for s, e, l in gold_ab[idx]["label"]}
        final_set = {(s, e, l) for s, e, l in final}
        stats["n_entities_from_ab_only_clusters"] += len(ab_set & final_set)
        stats["n_entities_added_beyond_ab"] += len(final_set - ab_set)

        gold_records.append({"text": text, "label": [[s, e, l] for s, e, l in final]})

    with open("gold_4way.json", "w", encoding="utf-8") as f:
        json.dump(gold_records, f, ensure_ascii=False, indent=2)

    n_gold_entities = sum(len(r["label"]) for r in gold_records)
    n_ab_entities = sum(len(r["label"]) for r in gold_ab)
    print("=" * 70)
    print("4-WAY АДЖУДИКАЦІЯ ЗАВЕРШЕНА (AB + C + D)")
    print("=" * 70)
    print(f"Текстів, де C виключено (з 6 непридатних): {stats['n_texts_c_excluded']}")
    print(f"\nSingleton-кластери (лише одне джерело помітило сутність):")
    for src, n in stats["singleton_by_source"].items():
        print(f"  {src}: {n}")
    print(f"\nБагатоджерельні кластери (2+ джерел, потребували вирішення): "
          f"{stats['multi_source_clusters']}")
    print(f"\nВідфільтровано хибних ALLERGEN (EXCLUDE_BEFORE, напр. 'cocoa "
          f"butter'->'butter'): {stats['n_excluded_false_positives']}")
    print(f"\nСутностей у adjudicated_gold.json (AB, 2 анотатори): {n_ab_entities}")
    print(f"Сутностей у gold_4way.json (AB+C+D):                  {n_gold_entities}")
    print(f"  Збережено з AB (є і в фінальному gold):  {stats['n_entities_from_ab_only_clusters']}")
    print(f"  Нових, доданих завдяки C/D:               {stats['n_entities_added_beyond_ab']}")
    print(f"  Втрачених з AB (перекриті кращим варіантом C/D): "
          f"{n_ab_entities - stats['n_entities_from_ab_only_clusters']}")
    print("\nЗбережено -> gold_4way.json")


if __name__ == "__main__":
    main()
