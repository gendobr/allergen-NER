"""
Повторний збір C (ChatGPT) і D (Gemini) для TASTEset -- фразовий формат
замість символьних офсетів.

Причина: agreement_analysis_4way_tasteset.py виявив, що 80% спанів C і 48%
спанів D для TASTEset потрапляють всередину слова (не на межу токена) --
LLM-и "збиваються з рахунку" символів у багаторядковому тексті (перевірено:
той самий C/D на ОДНОРЯДКОВИХ текстах OFF дає 0% таких помилок --
blind_annotations_C_clean.json/_D_clean.json, 1053/1009 спанів, 0
misaligned). Тому символьні офсети для TASTEset -- ненадійний формат виводу
для цих двох анотаторів.

Рішення: анотатор більше не рахує символи. Він повертає впорядкований (за
появою в тексті, згори вниз) список сутностей як ТОЧНІ підрядки (phrase),
скопійовані буквально з тексту. Офсети потім обчислюються детерміновано
скриптом (resolve_phrase_annotations_tasteset.py) пошуком підрядка в
канонічному тексті -- це усуває сам клас помилки (LLM більше не рахує
позиції), а не намагається виправити його постфактум.

A і B НЕ передопитуються -- в них 0% misaligned спанів (перевірено), офсетний
формат їм дався без проблем.

Usage:
    python build_blind_prompt_tasteset_phrase.py
"""

import json
import os

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(GOLD_DIR, "annotation_guidelines.md"), encoding="utf-8") as fh:
    guideline = fh.read().strip()

with open(os.path.join(GOLD_DIR, "annotation_guidelines_addendum.md"), encoding="utf-8") as fh:
    addendum = fh.read().strip()

with open(os.path.join(GOLD_DIR, "annotation_guidelines_addendum_tasteset.md"), encoding="utf-8") as fh:
    addendum_tasteset = fh.read().strip()

with open(os.path.join(GOLD_DIR, "blind_sample_texts_tasteset.json"), encoding="utf-8") as fh:
    texts = json.load(fh)

intro = """\
# Завдання: анотація алергенів у текстах TASTEset (сліпа анотація, фразовий формат)

Ти -- один із незалежних анотаторів у сліпому дослідженні inter-annotator
agreement. Розміти нижченаведені 100 текстів (рядки інгредієнтів рецептів)
за схемою розмітки, описаною в трьох документах нижче: базовий guideline,
загальний додаток до нього і додаток, специфічний для цього корпусу
(TASTEset). Дотримуйся ЛИШЕ цих документів -- не додавай власних категорій
і не змінюй схему.

Не консультуйся з жодними іншими джерелами, не намагайся вгадати, як
розмітили б інші анотатори чи автоматичний газетир -- твоя анотація має бути
незалежною.

ВАЖЛИВО: цього разу НЕ рахуй і не повертай символьні офсети (start/end).
Замість цього повертай сам розмічений фрагмент тексту (`phrase`) -- точну
копію підрядка, символ-в-символ, включно з регістром і пробілами всередині
фрази, скопійовану з наданого тексту. Офсети буде обчислено окремим
детермінованим скриптом на основі цих фраз.
"""

output_instructions = """\
# Формат відповіді

Поверни ОДИН JSON-масив зі 100 об'єктів, по одному на кожен текст, у ТОМУ Ж
ПОРЯДКУ, що й тексти нижче (індекси 0..99). Кожен об'єкт:

    {"entities": [{"phrase": "<точний підрядок з тексту>", "label": "LABEL"}, ...]}

- `phrase` -- точна копія фрагмента тексту (символ-в-символ, з тим самим
  регістром), БЕЗ жодних змін чи скорочень. НЕ повертай символьні офсети.
- `LABEL` -- один з чотирьох тегів: `ALLERGEN`, `ADDITIVE`, `DISCLAIMER`,
  `NEGATION` (див. додатки нижче -- більше жодних тегів).
- Список `entities` має бути у ПОРЯДКУ ПОЯВИ фрази в тексті (згори вниз,
  зліва направо) -- це критично важливо, якщо та сама фраза (наприклад,
  назва інгредієнта) трапляється в тексті більше одного разу: порядок
  визначає, до якого саме входження вона відноситься.
- Якщо в тексті немає жодної сутності -- `"entities": []` (це очікуваний,
  а не помилковий результат для частини текстів).
- НЕ повертай поле `text` (текст уже відомий за індексом, повторювати його
  не потрібно).
- Не повертай нічого, крім цього JSON-масиву (без пояснень до/після).

Приклад для одного тексту (не частина реальної вибірки):

    {"entities": [{"phrase": "mayonnaise", "label": "ALLERGEN"}, {"phrase": "dairy-free", "label": "NEGATION"}]}
"""

texts_block_lines = ["# Тексти для анотації (індекси 0..99)\n"]
for i, t in enumerate(texts):
    texts_block_lines.append(f"### [{i}]\n```\n{t}\n```\n")
texts_block = "\n".join(texts_block_lines)

full_prompt = "\n\n".join([
    intro,
    "# Базовий guideline\n\n" + guideline,
    "# Додаток 1 (загальні рішення проєкту)\n\n" + addendum,
    "# Додаток 2 (специфічний для TASTEset)\n\n" + addendum_tasteset,
    output_instructions,
    texts_block,
])

out_path = os.path.join(GOLD_DIR, "blind_annotation_prompt_tasteset_phrase.md")
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(full_prompt)

print(f"saved -> {out_path} ({len(full_prompt)} chars, {len(texts)} texts)")
