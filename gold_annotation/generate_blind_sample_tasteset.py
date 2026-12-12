"""
Генерація сліпої вибірки TASTEset для 4 незалежних LLM-анотаторів (A/B/C/D),
за тим самим принципом, що й blind_sample_texts.json для OFF (seed=42,
random.sample(pool, 100) з довжинного фільтра).

Довжинний фільтр НЕ можна скопіювати з OFF 1:1: там пул фільтрувався
300<=len<=700 (медіана відібраних ~461 симв.), бо OFF-декларації -- суцільний
текст складу. TASTEset -- рядки інгредієнтів рецепту (по одному на рядок),
структурно набагато коротші: на всьому корпусі (n=1000) min=7 p10=82 p25=117
median=152 p75=193 p90=246 max=457. OFF-фільтр (>=300) відсік би ~90% корпусу.

Замість цього -- фільтр 80<=len<=280, підібраний під РОЗПОДІЛ TASTEset (не
довільна константа з OFF): нижня межа відсікає тривіальні 1-рядкові недо-
тексти на кшталт "6 eggs\n" (7 симв.) чи "mushrooms\nwater\n" (16 симв.), що
дають анотаторам замало контексту для змістовної розмітки; верхня межа лишає
достатньо простору для composite/negation патернів (вони траплялись у
50-250-символьних прикладах при ручному огляді), не тягнучи вкрай рідкісні
довгі викиди (>300 симв., <5% корпусу). Пул після фільтра: 862/1000 записів
-- достатньо великий, щоб random.sample(pool, 100) лишався репрезентативним,
а не вичерпував майже весь пул (як було б із вужчим вікном).

Usage:
    python generate_blind_sample_tasteset.py
"""

import json
import os
import random
import sys

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
sys.path.insert(0, ROOT_DIR)
from annotate_tasteset import annotate_recipe  # noqa: E402

SRC_PATH = os.path.join(ROOT_DIR, "data", "TASTEset", "TASTEset_for_annotation.jsonl")
MIN_LEN, MAX_LEN = 80, 280

pool = []
with open(SRC_PATH, encoding="utf-8") as fh:
    for line in fh:
        rec = json.loads(line)
        text = rec["text"]
        if MIN_LEN <= len(text) <= MAX_LEN:
            pool.append(text)

random.seed(42)
sample = random.sample(pool, 100)

# Сліпа вибірка -- те, що реально йде анотаторам A/B/C/D (лише сирий текст,
# без жодних попередніх лейблів, так само як blind_sample_texts.json для OFF).
out_path = os.path.join(GOLD_DIR, "blind_sample_texts_tasteset.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(sample, fh, ensure_ascii=False, indent=2)

# Газетирна передрозмітка -- лише для внутрішньої перевірки вибірки перед
# відправкою анотаторам (не відправляється їм), той самий допоміжний артефакт,
# що gold_sim_100.py/gold_sim_100_readable.txt робив для OFF.
records = [{"text": text, "label": annotate_recipe(text)} for text in sample]

with open(os.path.join(GOLD_DIR, "gazetteer_presample_tasteset.json"), "w", encoding="utf-8") as fh:
    for r in records:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

with open(os.path.join(GOLD_DIR, "gazetteer_presample_tasteset_readable.txt"), "w", encoding="utf-8") as fh:
    for i, r in enumerate(records):
        fh.write(f"===== SAMPLE {i} =====\n")
        fh.write(r["text"] + "\n")
        for s, e, lbl in r["label"]:
            fh.write(f"  [{lbl}] {r['text'][s:e]!r}\n")
        fh.write("\n")

print(f"pool={len(pool)} (filter {MIN_LEN}<=len<={MAX_LEN}) sample=100")
print("saved -> blind_sample_texts_tasteset.json")
print("saved -> gazetteer_presample_tasteset.json / _readable.txt (internal review only)")
