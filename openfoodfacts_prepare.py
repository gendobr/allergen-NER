import json
import os

from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0  # детермінований результат langdetect

SRC = "data/drive-download-20260907T103632Z-1-001/allergen_products.json"
DST_DIR = "data/OpenFoodFacts_for_annotation"
CHUNK_SIZE = 2000

# Стоп-слова, характерні для англомовних списків інгредієнтів.
EN_HINTS = {
    "water", "sugar", "salt", "milk", "wheat", "flour", "and", "contains",
    "may", "traces", "acid", "natural", "flavouring", "flavour", "flavoring",
    "colour", "color", "oil", "starch", "whey", "cocoa", "butter", "yeast",
    "emulsifier", "preservative", "the", "with", "from", "of",
}


def is_english(text: str) -> bool:
    if not text or not text.strip():
        return False
    try:
        if detect(text) != "en":
            return False
    except Exception:
        return False
    # Додаткова перевірка на випадок хибних спрацювань langdetect на коротких рядках.
    tokens = {t.strip(".,;:()[]%").lower() for t in text.split()}
    return len(tokens & EN_HINTS) > 0


def main() -> None:
    with open(SRC, encoding="utf-8") as f:
        products = json.load(f)

    seen = set()
    kept = []
    for product in products:
        # Залишаємо записи, де вказані алергени або сліди алергенів.
        if not product.get("allergens") and not product.get("traces"):
            continue
        ingredients = product.get("ingredients")
        if not isinstance(ingredients, str):
            continue
        ingredients = ingredients.strip()
        if not ingredients or ingredients in seen:
            continue
        if not is_english(ingredients):
            continue
        seen.add(ingredients)
        kept.append(ingredients)

    os.makedirs(DST_DIR, exist_ok=True)
    n_chunks = 0
    for start in range(0, len(kept), CHUNK_SIZE):
        n_chunks += 1
        chunk = kept[start:start + CHUNK_SIZE]
        chunk_path = os.path.join(DST_DIR, f"part_{n_chunks:03d}.jsonl")
        with open(chunk_path, "w", encoding="utf-8") as out:
            for ingredients in chunk:
                out.write(json.dumps({"text": ingredients}, ensure_ascii=False) + "\n")

    print(f"Оброблено записів: {len(products)}")
    print(f"Збережено англомовних записів: {len(kept)}")
    print(f"Розбито на {n_chunks} фрагмент(и) по {CHUNK_SIZE} записів -> {DST_DIR}")


if __name__ == "__main__":
    main()
