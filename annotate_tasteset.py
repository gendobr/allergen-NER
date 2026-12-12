"""
TASTEset-специфічне розширення annotate_openfoodfacts.annotate() для
рецептурного тексту (інгредієнти рецептів, а не декларації на етикетках).

Ручний огляд 40 випадкових текстів TASTEset (2026-09-22) показав: базовий
газетир (annotate_openfoodfacts.py, калібрований на OFF-етикетках, Exact
F1=0.714 проти gold_4way.json) коректно переносить свою EXCLUDE_BEFORE-логіку
на рецепти (напр. "almond butter" -> лише 'almond', не 'butter'; "coconut
milk" -> нічого) і не дав жодного хибного спрацювання (FP) у вибірці. Але він
структурно НЕ бачить складені/готові інгредієнти рецептів, які імпліцитно
містять алерген, не називаючи його прямим словом зі словника: mayonnaise ->
egg, hollandaise sauce -> egg+dairy, graham cracker -> wheat, instant/vanilla
pudding -> dairy, "half-and-half" з дефісом замість пробілу (сам термін вже
є в ALLERGEN_TERMS як "half and half", але дефісна форма не матчиться
літеральним regex).

"ice cream" виявився тим самим компаунд-багом, що вже пояснює коментар біля
"milk chocolate"/"mozzarella cheese" в annotate_openfoodfacts.ALLERGEN_TERMS
(без нього матчиться лише "cream", обрізаючи "ice") -- виправлено ТАМ, у
базовому словнику (додано "ice cream" в категорію milk), а не тут: overlay
не може розширити вже зайнятий annotate()-ом спан, лише заповнити прогалини
(див. annotate_recipe нижче), тож для розширення існуючого матчу композитний
термін мусить брати участь у власному length-sort газетиру, а не в overlay.

НЕ додаємо родові терміни на кшталт "bread"/"pasta"/"tortilla"/"cracker"/
"noodle" без кваліфікатора: TASTEset рясніє формами на кшталт "corn
tortillas", "rice noodles", "gluten-free bread", тож такий запис одразу дав
би нові FP -- той самий компроміс, що вже пояснює, чому базовий словник не
тегує голе "flour" (може бути rice/almond/corn flour).

Огляд 150 додаткових текстів (той самий день) виявив ще один патерн:
"3 scoops dairy-free vanilla ice cream" / "dairy-free milk" -- annotate()
незалежно тегує NEGATION 'dairy-free' І ALLERGEN 'ice cream'/'milk' поруч,
бо NEGATION- і ALLERGEN-кандидати будуються окремими непересічними
проходами й не звіряються одне з одним. У label-тексті OFF such "X-free
ALLERGEN" сусідство майже не трапляється (там кажуть "soy milk"/"almond
milk", а не буквально "dairy-free milk"), а в розмовних рецептурних текстах
TASTEset це поширена форма. Виправлено нижче через _suppress_negated_allergens
-- той самий "post-filter за допомогою вже наявного словника" підхід, що й
composite-термінів.

Usage:
    from annotate_tasteset import annotate_recipe
    annotate_recipe(text)  # -> [[start, end, label], ...]
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from annotate_openfoodfacts import ALLERGEN_TERMS, annotate  # noqa: E402

# Складені/готові інгредієнти рецептів -> ALLERGEN (жодного ADDITIVE-кейсу
# серед знахідок огляду).
COMPOSITE_ALLERGEN_TERMS = [
    "mayonnaise",
    "hollandaise sauce", "hollandaise",
    "graham cracker", "graham crackers",
    "instant vanilla pudding", "vanilla pudding", "instant pudding",
    "hot dog bun", "hot dog buns",
    "hamburger bun", "hamburger buns",
    "submarine roll", "submarine rolls",
    "dinner roll", "dinner rolls",
    "half-and-half",
]


def _composite_candidates(text: str):
    candidates = []
    for term in COMPOSITE_ALLERGEN_TERMS:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(term) + r"s?(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        for m in pattern.finditer(text):
            candidates.append((m.start(), m.end(), "ALLERGEN"))
    return candidates


# "X-free" -> категорія ALLERGEN_TERMS, чиї терміни X стосується. Той самий
# набір коренів, що й annotate_openfoodfacts.ALLERGEN_KEYWORD_RE, обмежений
# лише категоріями алергенів (additive/preservative/colour/flavour там немає
# відповідної ALLERGEN_TERMS-категорії для звірки складу).
NEGATION_ROOT_TO_CATEGORY = {
    "dairy": "milk", "milk": "milk", "lactose": "milk",
    "egg": "eggs",
    "peanut": "peanuts",
    "nut": "nuts",
    "fish": "fish",
    "shellfish": "crustaceans", "crustacean": "crustaceans",
    "soy": "soybeans", "soya": "soybeans",
    "wheat": "cereals_gluten", "gluten": "cereals_gluten",
    "sesame": "sesame",
    "celery": "celery",
    "mustard": "mustard",
    "sulphite": "sulphites", "sulfite": "sulphites",
    "lupin": "lupin", "lupine": "lupin",
    "mollusc": "molluscs", "mollusk": "molluscs",
}
_FREE_RE = re.compile(r"\b([A-Za-z]+)[- ]free\b", re.IGNORECASE)


def _line_span_map(text: str):
    """(line_start, line_end, line_idx) для кожного рядка (кожен рядок --
    окремий інгредієнт у TASTEset)."""
    spans = []
    start = 0
    for i, line in enumerate(text.split("\n")):
        end = start + len(line)
        spans.append((start, end, i))
        start = end + 1
    return spans


def _line_of(pos: int, line_spans) -> int:
    for s, e, i in line_spans:
        if s <= pos <= e:
            return i
    return -1


def _suppress_negated_allergens(text: str, spans):
    """Прибирає ALLERGEN-спан, якщо в тому ж рядку РАНІШЕ вже є NEGATION
    "X-free" тієї ж категорії алергену (напр. "dairy-free vanilla ice
    cream" -- 'vanilla' між ними, тому проста суміжність символів (як
    EXCLUDE_BEFORE) не спрацювала б; рядок -- природна межа одного
    інгредієнта в TASTEset)."""
    line_spans = _line_span_map(text)
    negations = [
        (s, e, text[s:e]) for s, e, l in spans if l == "NEGATION"
    ]
    result = []
    for s, e, l in spans:
        if l != "ALLERGEN":
            result.append((s, e, l))
            continue
        span_text = text[s:e].lower().strip()
        suppressed = False
        for ns, ne, ntext in negations:
            if ns >= s or _line_of(ns, line_spans) != _line_of(s, line_spans):
                continue
            m = _FREE_RE.search(ntext)
            if not m:
                continue
            category = NEGATION_ROOT_TO_CATEGORY.get(m.group(1).lower())
            if not category:
                continue
            terms = {t.lower() for t in ALLERGEN_TERMS.get(category, [])}
            if span_text in terms or span_text.rstrip("s") in terms:
                suppressed = True
                break
        if not suppressed:
            result.append((s, e, l))
    return result


def annotate_recipe(text: str):
    """annotate_openfoodfacts.annotate(text) + composite-інгредієнти
    рецептів (лише там, де базовий газетир нічого не зайняв -- composite
    ніколи не перекриває/не замінює базові спани), мінус ALLERGEN-спани, що
    суперечать більш ранньому "X-free" в тому ж рядку."""
    base = [(s, e, l) for s, e, l in annotate(text)]
    occupied = [(s, e) for s, e, l in base]

    extra = []
    for s, e, l in sorted(_composite_candidates(text), key=lambda c: -(c[1] - c[0])):
        if any(s < o_e and e > o_s for o_s, o_e in occupied):
            continue
        extra.append((s, e, l))
        occupied.append((s, e))

    merged = base + extra
    merged.sort(key=lambda c: c[0])
    merged = _suppress_negated_allergens(text, merged)
    return [[s, e, l] for s, e, l in merged]
