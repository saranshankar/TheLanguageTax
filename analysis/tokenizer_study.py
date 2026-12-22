import yaml
import pandas as pd
from transformers import AutoTokenizer

with open("configs/models.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

sample_tasks = [
    {
        "task_id": "t1",
        "EN": "Book a flight from Chennai to Bengaluru for tomorrow morning.",
        "TA": "நாளை காலை சென்னையிலிருந்து பெங்களூருக்கு ஒரு விமானம் முன்பதிவு செய்.",
        "TL": "Naalai morning Chennai la irundhu Bengaluru ku oru flight book pannu."
    },
    {
        "task_id": "t2",
        "EN": "What is the weather in Madurai right now?",
        "TA": "இப்போது மதுரையில் வானிலை என்ன?",
        "TL": "Ippo Madurai la weather enna?"
    }
]

rows = []
for m in config["models"]:
    model_name = m["name"]
    print(f"Loading tokenizer: {model_name}")
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        print(f"  Skipping {model_name}: {e}")
        continue

    for t in sample_tasks:
        en_len = len(tok.encode(t["EN"], add_special_tokens=False))
        ta_len = len(tok.encode(t["TA"], add_special_tokens=False))
        tl_len = len(tok.encode(t["TL"], add_special_tokens=False))

        rows.append({
            "model": m["family"],
            "task_id": t["task_id"],
            "EN_tokens": en_len,
            "TA_tokens": ta_len,
            "TL_tokens": tl_len,
            "TA/EN_ratio": round(ta_len / en_len, 2),
            "TL/EN_ratio": round(tl_len / en_len, 2),
        })

df = pd.DataFrame(rows)
print("\n--- Phase 0 Tokenizer Results ---")
print(df.to_string(index=False))
df.to_csv("results/phase0_pilot.csv", index=False)
