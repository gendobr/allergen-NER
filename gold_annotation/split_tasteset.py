"""
Train/dev/test розбиття для TASTEset.golden.jsonl (1000 записів).

На відміну від OFF-корпусу (108 862 записи, split_for() у
ner_training/prepare_data.py, 90/5/5 -- виправдано розміром: навіть 5% дає
тисячі прикладів), TASTEset на порядок менший, тож 90/5/5 дав би dev/test
по ~50 записів -- занадто мало для стабільної оцінки. Використовуємо 70/15/15
(dev/test по ~150 записів кожен), той самий детермінований
MD5-хеш-за-текстом підхід, лише інші пороги -- жодних нових залежностей від
random seed.

Це JEDYNE джерело правди для розбиття: ner_training/prepare_data_tasteset.py
і gold_annotation/to_conll_tasteset.py обидва читають train_idx/dev_idx/
test_idx звідси, а не перераховують хеш самостійно -- гарантує, що .spacy і
.conll файли завжди узгоджені між собою.

Перевірка на "витік" між сплітами: оскільки спліт -- чиста функція від
ТЕКСТУ (MD5(text) % 100), два ідентичні тексти завжди потрапляють в один і
той самий спліт за конструкцією -- точний дубль не може протекти. Єдиний
реальний ризик -- НЕточні дублікати (напр. той самий рецепт з іншим
форматуванням пробілів/регістру), які нормалізуються до однакового рядка,
але хешуються по-різному через відмінності в сирих байтах. Перевіряємо це
окремо: нормалізуємо (lower + collapse whitespace) всі 1000 текстів і
шукаємо колізії, що потрапляють у різні спліти.

Результат:
    data/TASTEset/splits.json -- {"ratio": ..., "train": [idx,...],
        "dev": [...], "test": [...], "near_duplicate_leaks": [...]}

Usage:
    python split_tasteset.py
"""

import hashlib
import json
import os
import re

GOLD_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GOLD_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data", "TASTEset")
GOLDEN_PATH = os.path.join(DATA_DIR, "TASTEset.golden.jsonl")
OUT_PATH = os.path.join(DATA_DIR, "splits.json")

TRAIN_CUTOFF = 70
DEV_CUTOFF = 85  # 70..84 -> dev (15%), 85..99 -> test (15%)


def split_for(text: str) -> str:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    bucket = h % 100
    if bucket < TRAIN_CUTOFF:
        return "train"
    if bucket < DEV_CUTOFF:
        return "dev"
    return "test"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def main():
    with open(GOLDEN_PATH, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]

    buckets = {"train": [], "dev": [], "test": []}
    for r in records:
        buckets[split_for(r["text"])].append(r["idx"])
    for k in buckets:
        buckets[k].sort()

    idx_to_split = {}
    for split, idxs in buckets.items():
        for idx in idxs:
            idx_to_split[idx] = split

    norm_to_idxs = {}
    for r in records:
        norm_to_idxs.setdefault(normalize(r["text"]), []).append(r["idx"])

    leaks = []
    for norm, idxs in norm_to_idxs.items():
        if len(idxs) < 2:
            continue
        splits_here = {idx_to_split[i] for i in idxs}
        if len(splits_here) > 1:
            leaks.append({"idxs": idxs, "splits": sorted(splits_here)})

    out = {
        "ratio": "70/15/15",
        "n_records": len(records),
        "train": buckets["train"],
        "dev": buckets["dev"],
        "test": buckets["test"],
        "near_duplicate_leaks": leaks,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"TASTESET SPLIT (70/15/15, {len(records)} записів)")
    print("=" * 70)
    for split in ("train", "dev", "test"):
        print(f"  {split}: {len(buckets[split])} ({len(buckets[split]) / len(records):.1%})")
    if leaks:
        print(f"\nУВАГА: {len(leaks)} груп нормалізовано-однакових текстів "
              f"протікають між сплітами -- перегляньте splits.json['near_duplicate_leaks']:")
        for leak in leaks:
            print(f"  idx {leak['idxs']} -> spread across {leak['splits']}")
    else:
        print("\nБлизьких дублікатів, що протікають між сплітами, не знайдено.")
    print(f"\nЗбережено -> {OUT_PATH}")


if __name__ == "__main__":
    main()
