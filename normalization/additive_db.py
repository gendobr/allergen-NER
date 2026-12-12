"""
Довідник ADDITIVE: E-номер -> (назва, категорія) + зворотний словник
назва -> E-номер, і категоризація за діапазоном номерів для кодів, яких
немає в кураторській таблиці (Фаза 2 дослідницького завдання: "Decide how
the model should handle codes it's never seen").

Таблиця E_NUMBER_DB НЕ є повною офіційною базою EU (це вимагало б окремого
джерела/API) — це кураторський підмножина ~100 найпоширеніших добавок,
достатня для нормалізації того, що реально трапляється в OpenFoodFacts
ingredient-текстах і в ADDITIVE_TERMS annotate_openfoodfacts.py. Категорії —
за офіційною конвенцією діапазонів номерів EU (E1xx = барвники,
E2xx = консерванти, і т.д.), яка й використовується як RANGE-фолбек нижче.
"""

import difflib
import re

# ---------------------------------------------------------------------------
# Кураторська таблиця відомих E-номерів.
# ---------------------------------------------------------------------------
E_NUMBER_DB = {
    "E100": ("curcumin", "colour"),
    "E101": ("riboflavin", "colour"),
    "E120": ("cochineal", "colour"),
    "E122": ("azorubine", "colour"),
    "E129": ("allura red", "colour"),
    "E131": ("patent blue v", "colour"),
    "E132": ("indigotine", "colour"),
    "E140": ("chlorophylls", "colour"),
    "E150a": ("caramel colour (plain)", "colour"),
    "E150b": ("caramel colour (caustic sulphite)", "colour"),
    "E150c": ("caramel colour (ammonia)", "colour"),
    "E150d": ("caramel colour (sulphite ammonia)", "colour"),
    "E150": ("caramel colour", "colour"),
    "E160a": ("beta-carotene", "colour"),
    "E160b": ("annatto", "colour"),
    "E162": ("beetroot red", "colour"),
    "E163": ("anthocyanins", "colour"),
    "E170": ("calcium carbonate", "colour_anticaking"),
    "E171": ("titanium dioxide", "colour"),
    "E172": ("iron oxides", "colour"),
    "E200": ("sorbic acid", "preservative"),
    "E202": ("potassium sorbate", "preservative"),
    "E210": ("benzoic acid", "preservative"),
    "E211": ("sodium benzoate", "preservative"),
    "E220": ("sulphur dioxide", "preservative"),
    "E221": ("sodium sulphite", "preservative"),
    "E223": ("sodium metabisulphite", "preservative"),
    "E224": ("potassium metabisulphite", "preservative"),
    "E250": ("sodium nitrite", "preservative"),
    "E251": ("sodium nitrate", "preservative"),
    "E252": ("potassium nitrate", "preservative"),
    "E260": ("acetic acid", "acidity_regulator"),
    "E270": ("lactic acid", "acidity_regulator"),
    "E280": ("propionic acid", "preservative"),
    "E281": ("sodium propionate", "preservative"),
    "E282": ("calcium propionate", "preservative"),
    "E296": ("malic acid", "acidity_regulator"),
    "E297": ("fumaric acid", "acidity_regulator"),
    "E300": ("ascorbic acid", "antioxidant"),
    "E301": ("sodium ascorbate", "antioxidant"),
    "E306": ("tocopherol-rich extract", "antioxidant"),
    "E307": ("alpha-tocopherol", "antioxidant"),
    "E322": ("lecithin", "emulsifier"),
    "E325": ("sodium lactate", "acidity_regulator"),
    "E330": ("citric acid", "acidity_regulator"),
    "E331": ("sodium citrate", "acidity_regulator"),
    "E332": ("potassium citrate", "acidity_regulator"),
    "E338": ("phosphoric acid", "acidity_regulator"),
    "E339": ("sodium phosphate", "acidity_regulator"),
    "E340": ("potassium phosphate", "acidity_regulator"),
    "E400": ("alginic acid", "thickener"),
    "E401": ("sodium alginate", "thickener"),
    "E406": ("agar", "thickener"),
    "E407": ("carrageenan", "thickener"),
    "E410": ("locust bean gum", "thickener"),
    "E412": ("guar gum", "thickener"),
    "E413": ("tragacanth", "thickener"),
    "E414": ("gum arabic", "thickener"),
    "E415": ("xanthan gum", "thickener"),
    "E417": ("tara gum", "thickener"),
    "E420": ("sorbitol", "sweetener"),
    "E422": ("glycerol", "humectant"),
    "E440": ("pectin", "thickener"),
    "E450": ("diphosphates", "stabiliser"),
    "E451": ("triphosphates", "stabiliser"),
    "E460": ("cellulose", "thickener"),
    "E466": ("carboxymethyl cellulose", "thickener"),
    "E471": ("mono- and diglycerides of fatty acids", "emulsifier"),
    "E500": ("sodium bicarbonate", "raising_agent"),
    "E501": ("potassium carbonate", "raising_agent"),
    "E503": ("ammonium bicarbonate", "raising_agent"),
    "E504": ("magnesium carbonate", "anticaking"),
    "E508": ("potassium chloride", "gelling_agent"),
    "E509": ("calcium chloride", "firming_agent"),
    "E510": ("ammonium chloride", "flour_treatment"),
    "E516": ("calcium sulphate", "firming_agent"),
    "E524": ("sodium hydroxide", "acidity_regulator"),
    "E551": ("silicon dioxide", "anticaking"),
    "E552": ("calcium silicate", "anticaking"),
    "E570": ("fatty acids", "anticaking"),
    "E574": ("gluconic acid", "acidity_regulator"),
    "E575": ("glucono delta-lactone", "acidity_regulator"),
    "E621": ("monosodium glutamate", "flavour_enhancer"),
    "E622": ("monopotassium glutamate", "flavour_enhancer"),
    "E627": ("disodium guanylate", "flavour_enhancer"),
    "E631": ("disodium inosinate", "flavour_enhancer"),
    "E635": ("disodium ribonucleotides", "flavour_enhancer"),
    "E900": ("dimethylpolysiloxane", "antifoaming_agent"),
    "E901": ("beeswax", "glazing_agent"),
    "E903": ("carnauba wax", "glazing_agent"),
    "E904": ("shellac", "glazing_agent"),
    "E920": ("l-cysteine", "flour_treatment"),
    "E950": ("acesulfame potassium", "sweetener"),
    "E951": ("aspartame", "sweetener"),
    "E952": ("cyclamate", "sweetener"),
    "E954": ("saccharin", "sweetener"),
    "E955": ("sucralose", "sweetener"),
    "E960": ("steviol glycosides", "sweetener"),
    "E965": ("maltitol", "sweetener"),
    "E967": ("xylitol", "sweetener"),
    "E1103": ("invertase", "enzyme"),
    "E1200": ("polydextrose", "bulking_agent"),
    "E1400": ("modified starch (dextrin)", "thickener"),
    "E1442": ("hydroxypropyl distarch phosphate", "thickener"),
}

# Синоніми/варіанти написання назв (у т.ч. з ADDITIVE_TERMS
# annotate_openfoodfacts.py) -> канонічний E-номер.
NAME_TO_E = {
    "citric acid": "E330",
    "ascorbic acid": "E300",
    "vitamin c": "E300",
    "sodium benzoate": "E211",
    "potassium sorbate": "E202",
    "monosodium glutamate": "E621",
    "msg": "E621",
    "sodium nitrite": "E250",
    "sodium nitrate": "E251",
    "potassium nitrate": "E252",
    "lecithin": "E322",
    "soy lecithin": "E322",
    "soya lecithin": "E322",
    "xanthan gum": "E415",
    "guar gum": "E412",
    "carrageenan": "E407",
    "pectin": "E440",
    "mono- and diglycerides": "E471",
    "monoglycerides": "E471",
    "diglycerides": "E471",
    "calcium propionate": "E282",
    "sodium propionate": "E281",
    "sorbic acid": "E200",
    "benzoic acid": "E210",
    "phosphoric acid": "E338",
    "sodium bicarbonate": "E500",
    "baking soda": "E500",
    "disodium phosphate": "E339",
    "potassium chloride": "E508",
    "calcium chloride": "E509",
    "silicon dioxide": "E551",
    "titanium dioxide": "E171",
    "annatto": "E160b",
    "caramel colour": "E150",
    "caramel color": "E150",
    "riboflavin": "E101",
    "tocopherol": "E307",
    "mixed tocopherols": "E307",
    "vitamin e": "E307",
    "sodium citrate": "E331",
    "potassium citrate": "E332",
    "aspartame": "E951",
    "acesulfame potassium": "E950",
    "acesulfame k": "E950",
    "sucralose": "E955",
    "saccharin": "E954",
    "modified starch": "E1400",
    "modified food starch": "E1400",
    "ammonium bicarbonate": "E503",
    "calcium carbonate": "E170",
    "potassium bicarbonate": "E501",
    "sodium metabisulphite": "E223",
    "sodium metabisulfite": "E223",
}

# Категорія за діапазоном номера — фолбек для E-номерів, яких немає
# в E_NUMBER_DB (конвенція нумерації EU).
E_NUMBER_RANGES = [
    (100, 199, "colour"),
    (200, 299, "preservative"),
    (300, 399, "antioxidant_acidity_regulator"),
    (400, 499, "thickener_emulsifier_stabiliser"),
    (500, 599, "acidity_regulator_anticaking"),
    (600, 699, "flavour_enhancer"),
    (700, 799, "antibiotic"),
    (900, 999, "glazing_agent_sweetener_gas"),
    (1000, 1599, "modified_starch_or_misc"),
]

_E_CODE_RE = re.compile(r"\bE\s?-?(\d{3,4})\s?([a-dA-D])?\b", re.IGNORECASE)
_INS_CODE_RE = re.compile(r"\bINS\s?(\d{3,4})\s?([a-dA-D])?\b", re.IGNORECASE)


def _canonical_e_code(digits: str, letter: str | None) -> str:
    return f"E{digits}{(letter or '').lower()}"


def _range_category(digits: str) -> str:
    n = int(digits)
    for lo, hi, cat in E_NUMBER_RANGES:
        if lo <= n <= hi:
            return cat
    return "unclassified"


def normalize_additive(span_text: str):
    """
    Повертає dict: {e_number, name, category, match_type}.

    match_type: "e_number_known" | "e_number_range_fallback" |
                "name_exact" | "name_fuzzy" | "unmatched"
    """
    text = span_text.strip()

    m = _E_CODE_RE.search(text) or _INS_CODE_RE.search(text)
    if m:
        code = _canonical_e_code(m.group(1), m.group(2))
        if code in E_NUMBER_DB:
            name, category = E_NUMBER_DB[code]
            return {
                "e_number": code,
                "name": name,
                "category": category,
                "match_type": "e_number_known",
            }
        # невідомий конкретний код -> категорія за діапазоном номерів
        return {
            "e_number": code,
            "name": None,
            "category": _range_category(m.group(1)),
            "match_type": "e_number_range_fallback",
        }

    norm = re.sub(r"\s+", " ", text.lower()).strip(".,;:()[]\"'")
    if norm in NAME_TO_E:
        code = NAME_TO_E[norm]
        name, category = E_NUMBER_DB[code]
        return {
            "e_number": code,
            "name": name,
            "category": category,
            "match_type": "name_exact",
        }

    match = difflib.get_close_matches(norm, NAME_TO_E.keys(), n=1, cutoff=0.84)
    if match:
        code = NAME_TO_E[match[0]]
        name, category = E_NUMBER_DB[code]
        return {
            "e_number": code,
            "name": name,
            "category": category,
            "match_type": "name_fuzzy",
        }

    return {
        "e_number": None,
        "name": None,
        "category": None,
        "match_type": "unmatched",
    }
