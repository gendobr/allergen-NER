"""
Очищення сирих відповідей C (ChatGPT) і D (Gemini) для TASTEset -- обидва
файли, як і збережені вручну через веб-інтерфейс, містили дрібні JSON-
артефакти копіювання (той самий клас проблем, що вже вирішувався для OFF:
див. blind_annotations_C_clean.json/_report.json, blind_annotations_D_clean.
json/_report.json -- цей скрипт продовжує ту саму конвенцію "raw" ->
"_clean" + звіт про виправлення, лише для TASTEset).

Знайдені й виправлені дефекти (виявлено вручну по кожній помилці парсингу):
- C: 3x відсутня закриваюча лапка в лейблі ("ALLERGEN] замість "ALLERGEN"]).
- D: буквальні символи нового рядка всередині значень "text" замість \\n
  (json.loads(..., strict=False) дозволяє контрольні символи в рядках,
  без цього -- "Invalid control character"); 1x сторонній артефакт
  ="79" замість числа 79 в офсеті спану; і системний артефакт на ВСІХ 100
  записах -- Gemini скрізь повертає "text" рівно на 1 символ коротшим за
  канонічний (перевірено: 99/100 -- це відсутній кінцевий "\\n", 1/100 --
  реальна змінена цифра в тексті, "8 ounces" -> "10 ounces"), тоді як самі
  офсети спанів обчислені відносно ПОВНОГО (канонічного) тексту. Тому
  `text` кожного запису примусово замінюється на канонічний рядок з
  blind_sample_texts_tasteset.json (за індексом, а не порівнянням рядків)
  ПЕРЕД валідацією спанів -- інакше 13 цілком коректних спанів помилково
  відкидались би як "out of range" лише через відсутній кінцевий символ.

Після заміни text на канонічний -- валідація спанів (у межах рядка, без
само-перетинів, лише 4 дозволені лейбли); спани, що лишаються поза межами
навіть відносно канонічного тексту, -- це вже не артефакт копіювання, а
власна помилка підрахунку офсету анотатором, і такі відкидаються
(з фіксацією в report), а не вгадуються.

Usage:
    python clean_blind_annotations_tasteset.py
"""

import json
import os

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS = {"ALLERGEN", "ADDITIVE", "DISCLAIMER", "NEGATION"}

with open(os.path.join(GOLD_DIR, "blind_sample_texts_tasteset.json"), encoding="utf-8") as fh:
    EXPECTED_TEXTS = json.load(fh)


def validate(name, records, report):
    """Не кидає виняток на битий спан анотатора (це вже не синтаксична
    проблема JSON, а помилка обчислення офсету самим анотатором -- LLM,
    видно, "збивається з рахунку" символів на частині текстів у великому
    батчі). Такі спани відкидаються з label і фіксуються в report замість
    падіння всього пайплайна -- реальні дані про надійність анотатора C/D
    важливіші за мовчазне "виправлення" вгадуванням."""
    assert len(records) == 100, f"{name}: expected 100 records, got {len(records)}"
    dropped = 0
    for i, r in enumerate(records):
        original = r["text"]
        canonical = EXPECTED_TEXTS[i]
        if original != canonical:
            report.append(f"[{i}] annotator's echoed text differed from canonical (len {len(original)} vs {len(canonical)}) -- text replaced with canonical, offsets scored against canonical")
        text = r["text"] = canonical
        seen = []
        kept = []
        for s, e, lbl in r["label"]:
            if lbl not in LABELS:
                report.append(f"[{i}] dropped span ({s},{e}): bad label {lbl!r}")
                dropped += 1
                continue
            if not (0 <= s < e <= len(text)):
                report.append(f"[{i}] dropped span ({s},{e},{lbl}): out of range for text len={len(text)}")
                dropped += 1
                continue
            if any(e > os_ and s < oe_ for os_, oe_ in seen):
                report.append(f"[{i}] dropped span ({s},{e},{lbl}): overlaps an earlier kept span")
                dropped += 1
                continue
            seen.append((s, e))
            kept.append([s, e, lbl])
        r["label"] = kept
    if dropped:
        report.append(f"TOTAL dropped spans: {dropped}")


def clean_C():
    path = os.path.join(GOLD_DIR, "blind_annotations_C_tasteset.json")
    raw = open(path, encoding="utf-8").read()
    report = []
    n = raw.count('"ALLERGEN]')
    if n:
        raw = raw.replace('"ALLERGEN]', '"ALLERGEN"]')
        report.append(f"fixed {n}x missing closing quote on \"ALLERGEN] label")
    records = json.loads(raw)
    validate("C", records, report)
    return records, report


def clean_D():
    path = os.path.join(GOLD_DIR, "blind_annotations_D_tasteset.json")
    raw = open(path, encoding="utf-8").read()
    report = []
    n = raw.count('="79"')
    if n:
        raw = raw.replace('="79"', "79")
        report.append(f"fixed {n}x stray '=\"79\"' artifact -> numeric offset 79")
    records = json.loads(raw, strict=False)
    report.append("parsed with strict=False (literal newlines inside \"text\" strings, not \\n-escaped)")
    validate("D", records, report)
    return records, report


def main():
    for name, fn in (("C", clean_C), ("D", clean_D)):
        records, report = fn()
        out_path = os.path.join(GOLD_DIR, f"blind_annotations_{name}_tasteset_clean.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)
        report_path = os.path.join(GOLD_DIR, f"blind_annotations_{name}_tasteset_clean_report.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump({"fixes": report}, fh, ensure_ascii=False, indent=2)
        counts = {}
        zero = 0
        for r in records:
            if not r["label"]:
                zero += 1
            for s, e, lbl in r["label"]:
                counts[lbl] = counts.get(lbl, 0) + 1
        print(f"{name}: 100 records validated OK, labels={counts}, zero-entity={zero}")
        for line in report:
            print(f"  - {line}")
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
