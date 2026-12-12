"""
Злиття відповідей серії annotation_prompt_tasteset_batchNN_of_10.md
(build_annotation_series_tasteset.py) в один файл повної LLM-анотації всього
корпусу TASTEset (1000 записів) -- та сама фразова резолюція офсетів, що й
resolve_phrase_annotations_tasteset.py для пілоту (пошук підрядка з курсором,
детерміновано, а не LLM-ом), але тут по ГЛОБАЛЬНОМУ idx з кожного об'єкта
відповіді (а не за позицією в масиві), бо ідентифікація в цій серії
відбувається через `idx`, і батчі можуть прийти не по порядку.

Оновлено для ЧОТИРЬОХ незалежних анотаторів-LLM на батч (agent1..agent4, за
аналогією з пілотним A/B/C/D -- чотири незалежні повні проходи по всьому
корпусу, а не один авторитетний; agent3/agent4 -- відповіді від інших LLM,
додані пізніше тим самим форматом). Кожен трек резолюється і зберігається
ОКРЕМО (жодного злиття/голосування тут -- це справа майбутньої аджудикації,
як adjudicate_gold_4way_tasteset.py для пілоту):
    tasteset_full_series/response_batch01_of_10_agent1.json
    tasteset_full_series/response_batch01_of_10_agent2.json
    tasteset_full_series/response_batch01_of_10_agent3.json
    tasteset_full_series/response_batch01_of_10_agent4.json
    ...
кожен -- JSON-масив об'єктів {"idx": <глобальний індекс>, "entities": [...]}
(формат, заданий у build_annotation_series_tasteset.py). Скрипт обробляє
лише ті файли, що вже існують на диску, окремо для кожного агента -- можна
запускати повторно в міру надходження нових батчів/агентів.

Результат:
    data/TASTEset/TASTEset.llm_annotated_agent{1,2,3,4}.jsonl
    tasteset_full_series/resolve_series_report_agent{1,2,3,4}.json

Usage:
    python resolve_annotation_series_tasteset.py
"""

import json
import os

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
SERIES_DIR = os.path.join(GOLD_DIR, "tasteset_full_series")
SRC_PATH = os.path.join(ROOT_DIR, "data", "TASTEset", "TASTEset_for_annotation.jsonl")
LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}
N_BATCHES = 10
BATCH_SIZE = 100
AGENTS = ["agent1", "agent2", "agent3", "agent4"]

with open(SRC_PATH, encoding="utf-8") as fh:
    texts = [json.loads(line)["text"] for line in fh]
assert len(texts) == 1000, f"expected 1000 texts, got {len(texts)}"


def resolve_record(idx, text, entities, report):
    cursor = 0
    seen = []
    kept = []
    for ent in entities:
        if not isinstance(ent, dict):
            report.append(f"[{idx}] dropped malformed entity (not an object): {ent!r}")
            continue
        phrase = ent.get("phrase", "")
        lbl = ent.get("label", "")
        if lbl not in LABELS:
            report.append(f"[{idx}] dropped phrase {phrase!r}: bad label {lbl!r}")
            continue
        if not phrase:
            report.append(f"[{idx}] dropped empty phrase")
            continue
        pos = text.find(phrase, cursor)
        if pos == -1:
            pos = text.find(phrase)  # retry from start (order violation)
            if pos != -1:
                report.append(f"[{idx}] phrase {phrase!r} found out of expected order (retried from start)")
        if pos == -1:
            report.append(f"[{idx}] dropped phrase {phrase!r}: not found verbatim in text")
            continue
        s, e = pos, pos + len(phrase)
        if any(e > os_ and s < oe_ for os_, oe_ in seen):
            alt = text.find(phrase, e)
            found_alt = False
            while alt != -1:
                if not any(alt + len(phrase) > os_ and alt < oe_ for os_, oe_ in seen):
                    s, e = alt, alt + len(phrase)
                    found_alt = True
                    break
                alt = text.find(phrase, alt + 1)
            if not found_alt:
                report.append(f"[{idx}] dropped phrase {phrase!r} at ({s},{e}): overlaps an earlier kept span, no free occurrence found")
                continue
        seen.append((s, e))
        kept.append([s, e, lbl])
        cursor = e
    return kept


def resolve_agent(agent):
    out_path = os.path.join(ROOT_DIR, "data", "TASTEset", f"TASTEset.llm_annotated_{agent}.jsonl")
    resolved = {}  # global idx -> [[s,e,label], ...]
    report = []
    batches_found = []
    batches_missing = []

    for b in range(1, N_BATCHES + 1):
        resp_path = os.path.join(SERIES_DIR, f"response_batch{b:02d}_of_{N_BATCHES:02d}_{agent}.json")
        if not os.path.exists(resp_path):
            batches_missing.append(b)
            continue
        batches_found.append(b)
        with open(resp_path, encoding="utf-8") as fh:
            records = json.load(fh)
        lo, hi = (b - 1) * BATCH_SIZE, min(b * BATCH_SIZE, len(texts))
        expected_idx = set(range(lo, hi))
        seen_idx = set()
        for rec in records:
            idx = rec["idx"]
            if idx not in expected_idx:
                report.append(f"batch {b}: response idx {idx} outside expected range {lo}..{hi - 1}, skipped")
                continue
            if idx in seen_idx:
                report.append(f"batch {b}: duplicate idx {idx} in response, keeping first")
                continue
            seen_idx.add(idx)
            resolved[idx] = resolve_record(idx, texts[idx], rec["entities"], report)
        missing_in_batch = expected_idx - seen_idx
        for idx in sorted(missing_in_batch):
            report.append(f"batch {b}: idx {idx} missing from response (no entities collected)")

    if batches_missing:
        print(f"[{agent}] Ще не зібрано батчів: {batches_missing} -- буде оброблено лише те, що вже є.")

    out_records = []
    n_with_entities = 0
    for idx, text in enumerate(texts):
        if idx in resolved:
            label = resolved[idx]
            if label:
                n_with_entities += 1
        else:
            label = None  # ще не анотовано жодним батчем
        out_records.append({"idx": idx, "text": text, "label": label})

    with open(out_path, "w", encoding="utf-8") as fh:
        for r in out_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report_path = os.path.join(SERIES_DIR, f"resolve_series_report_{agent}.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump({"fixes": report}, fh, ensure_ascii=False, indent=2)

    n_resolved = len(resolved)
    print(f"[{agent}] Оброблено батчів: {batches_found} ({len(batches_found)}/{N_BATCHES})")
    print(f"[{agent}] Анотовано записів: {n_resolved}/1000 (з них {n_with_entities} мають хоча б одну сутність)")
    print(f"[{agent}] Проблем при резолюції (dropped/order violations): {len(report)}")
    print(f"[{agent}] Збережено -> {out_path}")
    print(f"[{agent}] Звіт -> {report_path}")
    print()


def main():
    for agent in AGENTS:
        resolve_agent(agent)


if __name__ == "__main__":
    main()
