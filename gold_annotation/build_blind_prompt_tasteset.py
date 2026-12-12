"""
Складає єдиний prompt-файл для сліпих LLM-анотаторів (A/B/C/D) TASTEset:
guideline + обидва addendum'и + інструкція з формату виводу + 100 текстів
сліпої вибірки (blind_sample_texts_tasteset.json), у порядку, що збігається
з індексами вибірки (потрібно для звірки при агрегації відповідей).

Анотатор отримує лише цей файл -- жодних газетирних передрозміток, жодних
підказок про інших анотаторів (сліпота методу).

Usage:
    python build_blind_prompt_tasteset.py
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
# Завдання: анотація алергенів у текстах TASTEset (сліпа анотація)

Ти -- один із незалежних анотаторів у сліпому дослідженні inter-annotator
agreement. Розміти нижченаведені 100 текстів (рядки інгредієнтів рецептів)
за схемою розмітки, описаною в трьох документах нижче: базовий guideline,
загальний додаток до нього і додаток, специфічний для цього корпусу
(TASTEset). Дотримуйся ЛИШЕ цих документів -- не додавай власних категорій
і не змінюй схему.

Не консультуйся з жодними іншими джерелами, не намагайся вгадати, як
розмітили б інші анотатори чи автоматичний газетир -- твоя анотація має бути
незалежною.
"""

output_instructions = """\
# Формат відповіді

Поверни ОДИН JSON-масив зі 100 об'єктів, по одному на кожен текст, у ТОМУ Ж
ПОРЯДКУ, що й тексти нижче (індекси 0..99). Кожен об'єкт:

    {"text": "<точна копія вхідного тексту>", "label": [[start, end, "LABEL"], ...]}

- `start`/`end` -- 0-indexed символьні офсети в межах `text` (Python-style,
  `text[start:end]` == розмічений фрагмент).
- `LABEL` -- один з чотирьох тегів: `ALLERGEN`, `ADDITIVE`, `DISCLAIMER`,
  `NEGATION` (див. додатки нижче -- більше жодних тегів).
- Якщо в тексті немає жодної сутності -- `"label": []` (це очікуваний,
  а не помилковий результат для частини текстів).
- Спани не повинні перетинатись одне з одним.
- Не повертай нічого, крім цього JSON-масиву (без пояснень до/після).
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

out_path = os.path.join(GOLD_DIR, "blind_annotation_prompt_tasteset.md")
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(full_prompt)

print(f"saved -> {out_path} ({len(full_prompt)} chars, {len(texts)} texts)")
