import json
import math
import pandas as pd

def load_logs(jsonl_path: str) -> pd.DataFrame:
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)

def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Computes SR, CPT, TPC, Retry Rate, and CPS per (model, condition, language)."""
    records = []
    for (model, cond, lang), g in df.groupby(["model", "condition", "language"]):
        total_tokens = (g["input_tokens"] + g["output_tokens"]).sum()
        total_calls = len(g)
        task_outcomes = g.groupby("task_id")["success_flag"].any()
        total_tasks = len(task_outcomes)
        solved_tasks = int(task_outcomes.sum())

        sr = solved_tasks / total_tasks if total_tasks > 0 else 0.0
        cpt = total_calls / total_tasks if total_tasks > 0 else 0.0
        tpc = total_tokens / total_calls if total_calls > 0 else 0.0
        retry_rate = (g.groupby("task_id")["attempt_index"].max() > 1).mean()
        cps = total_tokens / solved_tasks if solved_tasks > 0 else float("inf")

        records.append({
            "model": model,
            "condition": cond,
            "language": lang,
            "tasks": total_tasks,
            "solved": solved_tasks,
            "SR": sr,
            "CPT": cpt,
            "TPC": tpc,
            "retry_rate": retry_rate,
            "CPS": cps,
        })
    return pd.DataFrame(records)

def compute_attribution(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Computes LTI and exact 3-term log decomposition relative to EN."""
    en_df = summary_df[summary_df["language"] == "EN"].set_index(["model", "condition"])
    out = []
    for _, row in summary_df.iterrows():
        key = (row["model"], row["condition"])
        if key not in en_df.index or row["language"] == "EN":
            continue
        en = en_df.loc[key]
        if en["SR"] == 0 or row["SR"] == 0:
            continue

        lti = row["CPS"] / en["CPS"]
        log_lti = math.log(lti)
        log_tpc = math.log(row["TPC"] / en["TPC"])
        log_cpt = math.log(row["CPT"] / en["CPT"])
        log_sr = -math.log(row["SR"] / en["SR"])

        out.append({
            "model": row["model"],
            "condition": row["condition"],
            "language": row["language"],
            "LTI": round(lti, 3),
            "log_LTI": round(log_lti, 4),
            "token_share_%": round((log_tpc / log_lti) * 100, 1) if log_lti != 0 else 0.0,
            "calls_share_%": round((log_cpt / log_lti) * 100, 1) if log_lti != 0 else 0.0,
            "fail_share_%": round((log_sr / log_lti) * 100, 1) if log_lti != 0 else 0.0,
            "identity_err": round(abs(log_lti - (log_tpc + log_cpt + log_sr)), 10),
        })
    return pd.DataFrame(out)

if __name__ == "__main__":
    # Toy verification matching PRD Section 10: CPS = (TPC * CPT) / SR
    toy = pd.DataFrame([
        {"model": "demo", "condition": "baseline", "language": "EN", "tasks": 100, "solved": 90, "SR": 0.90, "CPT": 1.1, "TPC": 100.0, "retry_rate": 0.1, "CPS": (100.0 * 1.1) / 0.90},
        {"model": "demo", "condition": "baseline", "language": "TA", "tasks": 100, "solved": 72, "SR": 0.72, "CPT": 1.5, "TPC": 180.0, "retry_rate": 0.4, "CPS": (180.0 * 1.5) / 0.72},
        {"model": "demo", "condition": "baseline", "language": "TL", "tasks": 100, "solved": 75, "SR": 0.75, "CPT": 1.6, "TPC": 115.0, "retry_rate": 0.45, "CPS": (115.0 * 1.6) / 0.75},
    ])
    print("--- Toy Verification (Attribution Identity) ---")
    print(compute_attribution(toy).to_string(index=False))

    # Also parse your real dry-run log
    df_real = load_logs("results/logs/dry_run_test.jsonl")
    print("\n--- Dry-Run Log Summary ---")
    print(compute_summary(df_real).to_string(index=False))
