"""
Серія промптів для послідовної анотації ВСЬОГО корпусу TASTEset (1000
записів, data/TASTEset/TASTEset_for_annotation.jsonl) -- на відміну від
blind_annotation_prompt_tasteset_phrase.md, який був разовим промптом лише
для 100-текстової сліпої вибірки (blind_sample_texts_tasteset.json,
підмножина для IAA-дослідження).

Формат виводу -- той самий фразовий (entities: [{phrase, label}, ...]), що
довів свою надійність у пілоті (0% mid-word misalignment проти 80%/48% у
попередній офсетній версії, див. build_blind_prompt_tasteset_phrase.py).
Інструкції з guideline/addendum -- ідентичні пілоту, лише прибрано
"сліпе IAA дослідження" framing (тут один анотатор проходить весь корпус
послідовно, а не порівнюється з іншими).

Розбиття на батчі: 100 текстів/батч (той самий розмір, що вже підтвердив
себе в пілоті -- ~45K символів на промпт разом з фіксованим guideline-
overhead ~27.5K символів), 1000/100 = 10 батчів без остачі. Індекси в
кожному батчі -- ГЛОБАЛЬНІ (позиція в TASTEset_for_annotation.jsonl,
0..999), а не локальні 0..99 -- щоб відповіді з різних батчів/сесій можна
було однозначно змерджити назад у порядок оригінального файлу незалежно від
того, чи вони робляться в одному чаті послідовно, чи в окремих сесіях.

Usage:
    python build_annotation_series_tasteset.py
"""

import json
import os

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
SRC_PATH = os.path.join(ROOT_DIR, "data", "TASTEset", "TASTEset_for_annotation.jsonl")
OUT_DIR = os.path.join(GOLD_DIR, "tasteset_full_series")
BATCH_SIZE = 100

with open(os.path.join(GOLD_DIR, "annotation_guidelines.md"), encoding="utf-8") as fh:
    guideline = fh.read().strip()

with open(os.path.join(GOLD_DIR, "annotation_guidelines_addendum.md"), encoding="utf-8") as fh:
    addendum = fh.read().strip()

with open(os.path.join(GOLD_DIR, "annotation_guidelines_addendum_tasteset.md"), encoding="utf-8") as fh:
    addendum_tasteset = fh.read().strip()

texts = []
with open(SRC_PATH, encoding="utf-8") as fh:
    for line in fh:
        texts.append(json.loads(line)["text"])
assert len(texts) == 1000, f"expected 1000 texts, got {len(texts)}"

os.makedirs(OUT_DIR, exist_ok=True)

n_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

for b in range(n_batches):
    lo = b * BATCH_SIZE
    hi = min(lo + BATCH_SIZE, len(texts))
    batch_texts = texts[lo:hi]

    intro = f"""\
# Завдання: анотація алергенів у текстах TASTEset (батч {b + 1}/{n_batches}, фразовий формат)

Це один батч послідовної анотації ВСЬОГО корпусу TASTEset (1000 рецептів,
розбитих на {n_batches} батчів по {BATCH_SIZE}). Розміти нижченаведені
{hi - lo} текстів (рядки інгредієнтів рецептів) за схемою розмітки, описаною
в трьох документах нижче: базовий guideline, загальний додаток до нього і
додаток, специфічний для цього корпусу (TASTEset). Дотримуйся ЛИШЕ цих
документів -- не додавай власних категорій і не змінюй схему.

Дотримуйся тих самих принципів розмітки в КОЖНОМУ батчі цієї серії --
консистентність між батчами важливіша за консистентність з іншими
анотаторами (тут інших анотаторів немає, це один прохід по всьому корпусу).

ВАЖЛИВО: не рахуй і не повертай символьні офсети (start/end). Замість цього
повертай сам розмічений фрагмент тексту (`phrase`) -- точну копію підрядка,
символ-в-символ, включно з регістром і пробілами всередині фрази, скопійовану
з наданого тексту. Офсети буде обчислено окремим детермінованим скриптом на
основі цих фраз.

Кожен текст позначений його ГЛОБАЛЬНИМ індексом у корпусі (не 0..{hi - lo - 1},
а {lo}..{hi - 1}) -- використовуй цей індекс у відповіді, він потрібен для
злиття всіх батчів у єдиний файл.
"""

    output_instructions = f"""\
# Формат відповіді

Поверни ОДИН JSON-масив з {hi - lo} об'єктів, по одному на кожен текст, у
ТОМУ Ж ПОРЯДКУ, що й тексти нижче (глобальні індекси {lo}..{hi - 1}). Кожен
об'єкт:

    {{"idx": <глобальний індекс тексту>, "entities": [{{"phrase": "<точний підрядок з тексту>", "label": "LABEL"}}, ...]}}

- `idx` -- глобальний індекс тексту, ЯК ВІН ПОЗНАЧЕНИЙ нижче (наприклад
  `### [{lo}]`) -- обов'язково, використовується для злиття батчів.
- `phrase` -- точна копія фрагмента тексту (символ-в-символ, з тим самим
  регістром), БЕЗ жодних змін чи скорочень. НЕ повертай символьні офсети.
- `LABEL` -- один з чотирьох тегів: `ALLERGEN`, `ADDITIVE`, `DISCLAIMER`,
  `NEGATION` (див. додатки нижче -- більше жодних тегів).
- Список `entities` має бути у ПОРЯДКУ ПОЯВИ фрази в тексті (згори вниз,
  зліва направо) -- це критично важливо, якщо та сама фраза трапляється в
  тексті більше одного разу: порядок визначає, до якого саме входження вона
  відноситься.
- Якщо в тексті немає жодної сутності -- `"entities": []` (це очікуваний,
  а не помилковий результат для частини текстів).
- НЕ повертай поле `text` (текст уже відомий за індексом, повторювати його
  не потрібно).
- Не повертай нічого, крім цього JSON-масиву (без пояснень до/після).

Приклад для одного тексту (не частина реальної вибірки):

    {{"idx": 42, "entities": [{{"phrase": "mayonnaise", "label": "ALLERGEN"}}, {{"phrase": "dairy-free", "label": "NEGATION"}}]}}
"""

    texts_block_lines = [f"# Тексти для анотації (глобальні індекси {lo}..{hi - 1})\n"]
    for i in range(lo, hi):
        texts_block_lines.append(f"### [{i}]\n```\n{texts[i]}\n```\n")
    texts_block = "\n".join(texts_block_lines)

    full_prompt = "\n\n".join([
        intro,
        "# Базовий guideline\n\n" + guideline,
        "# Додаток 1 (загальні рішення проєкту)\n\n" + addendum,
        "# Додаток 2 (специфічний для TASTEset)\n\n" + addendum_tasteset,
        output_instructions,
        texts_block,
    ])

    out_path = os.path.join(OUT_DIR, f"annotation_prompt_tasteset_batch{b + 1:02d}_of_{n_batches:02d}.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(full_prompt)
    print(f"saved -> {out_path} ({len(full_prompt)} chars, {hi - lo} texts, global idx {lo}..{hi - 1})")

print(f"\n{n_batches} батчів збережено в {OUT_DIR}/")
print("Далі: послідовно згодовуй батчі LLM (той самий чат або окремі -- ідентифікація за idx),")
print("зберігай кожну відповідь як tasteset_full_series/response_batch01_of_10.json і т.д.,")
print("потім запусти resolve_annotation_series_tasteset.py для злиття в один файл.")
