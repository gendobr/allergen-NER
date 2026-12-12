import pandas as pd
import json

df = pd.read_csv(
    "data/TASTEset.csv"
)  # або TASTEset-2.0.csv

with open(
    "data/TASTEset_for_annotation.jsonl",
    "w",
    encoding="utf-8",
) as f:
    for _, row in df.iterrows():
        record = {
            "text": row["ingredients"]
        }  # назва колонки залежить від версії файлу — перевірте заголовки CSV
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
