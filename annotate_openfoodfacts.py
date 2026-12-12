"""
Правило-орієнтована (gazetteer/regex) попередня розмітка (pre-annotation) для
частин data/OpenFoodFacts_for_annotation/part_NNN.jsonl.

Розставляє сутності типів ALLERGEN / ADDITIVE / DISCLAIMER / NEGATION
(схема — див. пам'ять entity-types; категорії алергенів — Regulation (EU)
No 1169/2011, Annex II) і зберігає результат у форматі, який імпортується
в Doccano (sequence labeling JSONL): {"text": ..., "label": [[start, end, "LABEL"], ...]}.

Це ЕВРИСТИЧНА попередня розмітка (silver-annotation), а не золотий стандарт —
її призначення пришвидшити ручне анотування в Doccano, а не замінити його.
Розмітку обов'язково потрібно перевірити й виправити вручну.

INGREDIENT (опціональний тип) свідомо НЕ розставляється автоматично — його
покриття надто шумне для gazetteer-підходу (будь-яке слово на кшталт "water",
"sugar", "salt" тощо), тож цей тип залишено на розсуд анотатора.
"""

import argparse
import json
import re

# ---------------------------------------------------------------------------
# Газетир алергенів (14 категорій Annex II Regulation (EU) No 1169/2011).
# Мітка сутності для всіх категорій — єдина ALLERGEN (підкатегорія тут лише
# для читабельності газетиру, у розмітку Doccano вона не потрапляє).
# ---------------------------------------------------------------------------
ALLERGEN_TERMS = {
    "milk": [
        "milk", "milk powder", "powdered milk", "dried milk", "milk solids",
        "milk protein", "milk protein concentrate", "milk fat", "whole milk",
        "skimmed milk", "skim milk", "semi-skimmed milk", "milk chocolate",
        "buttermilk", "whey", "whey powder", "whey protein",
        "whey protein concentrate", "whey protein isolate", "casein",
        "caseinate", "sodium caseinate", "calcium caseinate", "lactose",
        "lactoglobulin", "lactalbumin", "milk cream", "cream", "butter",
        "butter oil", "butterfat", "cheese", "cheese powder", "yogurt",
        "yoghurt", "ghee", "curd",
        # Складені назви сирів/вершків: без них annotate() матчив лише
        # родове слово ("cheese"/"cream") і обрізав уточнювач ("mozzarella",
        # "sour" тощо) — саме це пояснювало 66-67% ALLERGEN FP/FN при звірці
        # з adjudicated gold (знахідка 3 з крок-5).
        "mozzarella", "mozzarella cheese", "cheddar", "cheddar cheese",
        "parmesan", "parmesan cheese", "romano", "romano cheese",
        "asiago", "asiago cheese", "ricotta", "ricotta cheese",
        "provolone", "provolone cheese", "gouda", "gouda cheese",
        "brie", "feta", "feta cheese", "cream cheese", "cottage cheese",
        "swiss cheese", "monterey jack", "colby", "colby cheese",
        "pepper jack", "blue cheese", "havarti", "gruyere",
        "heavy cream", "sour cream", "whipping cream", "half and half",
        "ice cream",
    ],
    "eggs": [
        "egg", "eggs", "egg white", "egg whites", "egg yolk", "egg yolks",
        "whole egg", "dried egg", "egg powder", "powdered egg",
        "egg albumin", "albumin", "ovalbumin", "pasteurised egg",
        "liquid egg",
    ],
    "peanuts": [
        "peanut", "peanuts", "peanut oil", "peanut butter", "peanut flour",
        "groundnut", "groundnuts", "groundnut oil", "arachis oil",
    ],
    "nuts": [
        "almond", "almonds", "almond flour", "almond milk", "hazelnut",
        "hazelnuts", "walnut", "walnuts", "cashew", "cashews", "pecan",
        "pecans", "brazil nut", "brazil nuts", "pistachio", "pistachios",
        "macadamia", "macadamia nut", "macadamia nuts", "pine nut",
        "pine nuts", "mixed nuts", "tree nuts", "nuts",
    ],
    "fish": [
        "fish", "fish oil", "fish sauce", "fish extract", "fish gelatin",
        "fish gelatine", "fish stock", "anchovy", "anchovies", "cod",
        "salmon", "tuna", "herring", "mackerel", "sardine", "sardines",
        "haddock", "trout", "bonito",
        # Додано з analyze_product_label/allergen_detector_gpu.py
        # KNOWLEDGE_BASE + ALLERGEN_KEYWORDS: поширені види риби, яких не
        # було в оригінальному газетирі.
        "swordfish", "halibut", "flounder", "dover sole", "lemon sole",
        "perch", "bass",
        "pike", "carp", "eel", "sturgeon", "caviar", "roe", "snapper",
        "grouper", "catfish", "basa", "pangasius", "tilapia", "mullet",
        "marlin", "pollock", "hake", "plaice", "shark", "surimi",
        "kamaboko",
        # "Пастки" — назви, що звучать не по-рибному, але позначають рибу
        # (звідти ж джерело; корисно саме для silver-annotation recall).
        "mutton snapper", "muttonfish", "beef-flesh shark",
        "whale-flesh shark", "porkfish", "pigfish", "mudcat",
        "chucklehead", "sea robin", "canary rockfish", "flying gurnard",
        "porcupinefish", "alligator gar", "houndshark", "smooth-hound",
        "blowfish", "burrfish", "silverfish",
    ],
    "crustaceans": [
        "shrimp", "shrimps", "prawn", "prawns", "crab", "crabs", "lobster",
        "lobsters", "crayfish", "langoustine", "crustacean", "crustaceans",
    ],
    "soybeans": [
        "soy", "soya", "soybean", "soybeans", "soy protein", "soya protein",
        "soy lecithin", "soya lecithin", "soy sauce", "soya sauce",
        "soy flour", "soya flour", "soy oil", "soybean oil", "soya oil",
        "tofu", "edamame", "tamari", "soy isolate", "soya isolate",
    ],
    "cereals_gluten": [
        "wheat", "wheat flour", "wholewheat", "whole wheat",
        "whole wheat flour", "wheat starch", "wheat gluten", "wheat bran",
        "wheat germ", "wheat protein", "durum wheat", "semolina", "spelt",
        "kamut", "barley", "barley malt", "barley flour", "malted barley",
        "malt extract", "malt", "rye", "rye flour", "oat", "oats",
        "oat flour", "oat flakes", "oatmeal", "triticale", "gluten",
    ],
    "sesame": [
        "sesame", "sesame seed", "sesame seeds", "sesame oil",
        "sesame flour", "tahini",
    ],
    "celery": [
        "celery", "celery seed", "celery seeds", "celeriac", "celery salt",
        "celery extract",
    ],
    "mustard": [
        "mustard", "mustard seed", "mustard seeds", "mustard flour",
        "mustard oil", "dijon mustard",
    ],
    "sulphites": [
        "sulphur dioxide", "sulfur dioxide", "sulphites", "sulphite",
        "sulfites", "sulfite", "sodium sulphite", "sodium sulfite",
        "sodium metabisulphite", "sodium metabisulfite",
        "potassium metabisulphite", "potassium metabisulfite",
        "potassium bisulphite", "sodium bisulphite",
    ],
    "lupin": [
        "lupin", "lupine", "lupin flour", "lupine flour", "lupin seed",
        "lupin bean", "sweet lupin",
    ],
    "molluscs": [
        "mussel", "mussels", "oyster", "oysters", "squid", "octopus",
        "clam", "clams", "scallop", "scallops", "snail", "snails", "whelk",
        "abalone", "cuttlefish", "mollusc", "molluscs", "mollusk",
        "mollusks",
    ],
}

# Терміни, перед якими алергенний термін НЕ слід розпізнавати (компаунди, що
# насправді не містять цей алерген), напр. "cocoa butter" — не молочний продукт.
EXCLUDE_BEFORE = {
    "butter": {"cocoa", "peanut", "shea", "coconut", "apple", "almond",
               "mango", "cashew", "sunflower"},
    "cream": {"coconut", "creamed"},
    "curd": {"bean", "soy", "soya"},
    "milk": {"coconut", "almond", "oat", "soy", "soya", "rice", "cashew"},
}

# ---------------------------------------------------------------------------
# Добавки: E-номери / INS-номери + типові назви (окремо від алергенів).
# ---------------------------------------------------------------------------
ADDITIVE_TERMS = [
    "citric acid", "ascorbic acid", "sodium benzoate", "potassium sorbate",
    "monosodium glutamate", "sodium nitrite", "sodium nitrate",
    "potassium nitrate", "lecithin", "xanthan gum", "guar gum",
    "carrageenan", "pectin", "mono- and diglycerides", "monoglycerides",
    "diglycerides", "calcium propionate", "sodium propionate",
    "sorbic acid", "benzoic acid", "phosphoric acid", "sodium bicarbonate",
    "baking soda",  # колоквіальний синонім sodium bicarbonate
    "disodium phosphate", "potassium chloride", "calcium chloride",
    "silicon dioxide", "titanium dioxide", "annatto", "caramel colour",
    "caramel color", "riboflavin", "tocopherol", "mixed tocopherols",
    "sodium citrate", "potassium citrate", "aspartame",
    "acesulfame potassium", "sucralose", "saccharin", "modified starch",
    "modified food starch", "ammonium bicarbonate", "calcium carbonate",
    "potassium bicarbonate", "sodium metabisulphite",  # також сульфіт-алерген
]
ADDITIVE_REGEXES = [
    re.compile(r"\bE\s?-?\d{3,4}[a-z]?\b", re.IGNORECASE),
    re.compile(r"\bINS\s?\d{3,4}[a-z]?\b", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# DISCLAIMER: застереження про можливий вміст алергену. Захоплюємо весь
# застережний зворот (до крапки/крапки з комою/кінця рядка), включно з
# перерахованими алергенами — окремо ALLERGEN усередині не тегуємо (плоска
# розмітка, DISCLAIMER має пріоритет).
# ---------------------------------------------------------------------------
DISCLAIMER_PATTERNS = [
    # [^.;\[\]\n] (без "()" у винятках): дозволяємо спану переходити через
    # дужки, бо перелік алергенів у "may contain traces of wheat (including
    # gluten)" часто йде саме в дужках — раніше "(" обривала спан, і
    # алергени всередині дужок тегувались окремо як ALLERGEN замість
    # поглинання в DISCLAIMER.
    re.compile(r"\bmay contain( traces of)?[^.;\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\btraces of[^.;\[\]\n]{1,100} may be present\b", re.IGNORECASE),
    re.compile(
        r"\b(produced|made|manufactured|packed|processed) (in|on) (a|the) "
        r"(facility|factory|equipment|premises|plant) that (also )?"
        r"(processes|handles|uses)[^.;\[\]\n]{1,100}",
        re.IGNORECASE,
    ),
    # "packed/packaged on shared equipment with X" — без "a/the ... that also
    # processes/handles/uses" структури, тому не покривався попереднім
    # патерном; ціле речення-дисклеймер пропускалось повністю (знахідка 1
    # з крок-5 порівняння annotate() з adjudicated gold).
    re.compile(
        r"\b(packed|packaged|produced|made|manufactured|processed)\s+"
        r"(in|on|using)\s+shared\s+(equipment|facilit(y|ies)|lines?|"
        r"machinery)\s+with[^.;\[\]\n]{1,100}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot suitable for (people|persons|those) with[^.;\[\]\n]{1,100}"
        r"allerg(y|ies)\b",
        re.IGNORECASE,
    ),
]

# ---------------------------------------------------------------------------
# NEGATION: явне заперечення наявності алергену/добавки. Щоб не хапати
# нерелевантні "X-free" (напр. "sugar-free", "fat-free"), перевіряємо, що
# в межах збігу є слово, пов'язане з алергеном/добавкою.
# ---------------------------------------------------------------------------
ALLERGEN_KEYWORD_RE = re.compile(
    r"\b(gluten|dairy|milk|lactose|egg|nut|peanut|soy|soya|wheat|fish|"
    r"shellfish|crustacean|sesame|celery|mustard|sulphite|sulfite|lupin|"
    r"lupine|mollusc|mollusk|additive|preservative|colour|color|"
    r"flavour|flavor)\b",
    re.IGNORECASE,
)
NEGATION_PATTERNS = [
    re.compile(
        r"\b(gluten|dairy|milk|lactose|egg|nut|peanut|soy|soya|wheat|fish|"
        r"shellfish|crustacean|sesame|celery|mustard|sulphite|sulfite|"
        r"lupin|lupine|mollusc|mollusk)[- ]free\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bfree from[^.;()\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\bfree of[^.;()\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\bcontains no[^.;()\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\bno added[^.;()\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\bdoes not contain[^.;()\[\]\n]{1,100}", re.IGNORECASE),
    re.compile(r"\bwithout (added )?[^.;()\[\]\n]{1,100}", re.IGNORECASE),
]

PRIORITY = {"DISCLAIMER": 3, "NEGATION": 2, "ALLERGEN": 1, "ADDITIVE": 0}


def _word_before(text: str, start: int) -> str:
    prefix = text[:start].rstrip()
    m = re.search(r"([A-Za-z]+)\s*$", prefix)
    return m.group(1).lower() if m else ""


def _allergen_candidates(text: str):
    candidates = []
    for terms in ALLERGEN_TERMS.values():
        for term in terms:
            # (?<![A-Za-z0-9]) / (?![A-Za-z0-9]) замість \b: \b не бачить
            # межі слова між "_" та літерою (обидва — \w), тому пропускав
            # EU-стиль виділення алергенів на кшталт "_Wheat_", "_Milk_".
            pattern = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(term) + r"s?(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            for m in pattern.finditer(text):
                base_term = term.split()[-1].lower()
                exclude = EXCLUDE_BEFORE.get(base_term)
                if exclude and _word_before(text, m.start()) in exclude:
                    continue
                candidates.append((m.start(), m.end(), "ALLERGEN"))
    return candidates


def _additive_candidates(text: str):
    candidates = []
    for term in ADDITIVE_TERMS:
        # Той самий фікс меж слова, що й у _allergen_candidates, плюс
        # опційне "s?" — раніше форми множини (напр. "lecithins") не
        # матчились, бо тут "s?" не додавався взагалі.
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(term) + r"s?(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        for m in pattern.finditer(text):
            candidates.append((m.start(), m.end(), "ADDITIVE"))
    for regex in ADDITIVE_REGEXES:
        for m in regex.finditer(text):
            candidates.append((m.start(), m.end(), "ADDITIVE"))
    return candidates


def _trim_trailing(text: str, start: int, end: int) -> int:
    """Обрізає кінцеві пробіли й "висячу" кому в кінці спану.

    [^.;\\[\\]\\n]{1,100} у DISCLAIMER_PATTERNS жадібно захоплює кінцеві
    пробіли/кому перед межею (крапкою/дужкою/кінцем рядка) — саме тому
    межа спану була нестабільною (крапка/кома то входить, то ні),
    що обвалювало exact-match F1 при звірці з gold (знахідка 2 з крок-5).
    """
    while end > start and text[end - 1] in " \t,":
        end -= 1
    return end


def _disclaimer_candidates(text: str):
    candidates = []
    for pattern in DISCLAIMER_PATTERNS:
        for m in pattern.finditer(text):
            end = _trim_trailing(text, m.start(), m.end())
            candidates.append((m.start(), end, "DISCLAIMER"))
    return candidates


def _negation_candidates(text: str):
    candidates = []
    for pattern in NEGATION_PATTERNS:
        for m in pattern.finditer(text):
            span = text[m.start():m.end()]
            if not ALLERGEN_KEYWORD_RE.search(span):
                continue
            candidates.append((m.start(), m.end(), "NEGATION"))
    return candidates


def annotate(text: str):
    """Повертає невперетинні спани [[start, end, label], ...] для тексту."""
    candidates = (
        _disclaimer_candidates(text)
        + _negation_candidates(text)
        + _allergen_candidates(text)
        + _additive_candidates(text)
    )
    # Найдовші/найпріоритетніші збіги першими; жадібно відкидаємо перетини.
    candidates.sort(key=lambda c: (-PRIORITY[c[2]], -(c[1] - c[0]), c[0]))

    accepted = []
    occupied = []  # список (start, end) прийнятих спанів
    for start, end, label in candidates:
        if any(start < o_end and end > o_start for o_start, o_end in occupied):
            continue
        accepted.append((start, end, label))
        occupied.append((start, end))

    accepted.sort(key=lambda c: c[0])
    return [[s, e, label] for s, e, label in accepted]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Евристична pre-annotation файлу *_for_annotation.jsonl у "
            "формат, що імпортується в Doccano."
        )
    )
    parser.add_argument("src", help="Вхідний jsonl-файл ({'text': ...})")
    parser.add_argument(
        "-o", "--out", default=None,
        help="Вихідний jsonl-файл (за замовчуванням <src>.annotated.jsonl)",
    )
    args = parser.parse_args()

    out_path = args.out or re.sub(r"\.jsonl$", ".annotated.jsonl", args.src)

    n = 0
    n_entities = 0
    with open(args.src, encoding="utf-8") as f_in, \
            open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = record["text"]
            labels = annotate(text)
            f_out.write(
                json.dumps({"text": text, "label": labels}, ensure_ascii=False)
                + "\n"
            )
            n += 1
            n_entities += len(labels)

    print(f"Оброблено записів: {n}")
    print(f"Розставлено сутностей: {n_entities} (у середньому {n_entities / n:.1f} на запис)")
    print(f"Результат -> {out_path}")


if __name__ == "__main__":
    main()
