import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from analysis.metrics import compute_attribution, compute_summary, load_logs

DEFAULT_LOGS = [
    "results/logs/pilot_en_clean.jsonl",
    "results/logs/pilot_tatl_final.jsonl",
    "results/logs/pilot_gemma2_9b.jsonl",
]
DEFAULT_FERTILITY = "results/phase0_pilot.csv"
DEFAULT_OUT_DIR = "results/tables"

MODEL_ORDER = ["qwen2.5:7b-instruct", "gemma2:9b"]
LANG_ORDER = ["EN", "TL", "TA"]
ERROR_CLASSES = [f"E{i}" for i in range(1, 9)]


def _model_sort_key(series: pd.Series) -> pd.Series:
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return series.map(lambda x: order.get(x, len(order)))


def _lang_sort_key(series: pd.Series) -> pd.Series:
    order = {l: i for i, l in enumerate(LANG_ORDER)}
    return series.map(lambda x: order.get(x, len(order)))


def _model_family(model_name: str) -> str:
    low = model_name.lower()
    if "qwen" in low:
        return "qwen"
    if "gemma" in low:
        return "gemma"
    if "llama" in low:
        return "llama"
    return low.split(":")[0]


def load_combined_logs(log_paths: list[str]) -> pd.DataFrame:
    frames = [load_logs(p) for p in log_paths]
    df = pd.concat(frames, ignore_index=True)
    df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
    return df


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    summary = compute_summary(df)
    summary = summary.sort_values(
        by=["model", "condition", "language"],
        key=lambda col: _model_sort_key(col)
        if col.name == "model"
        else _lang_sort_key(col)
        if col.name == "language"
        else col,
    ).reset_index(drop=True)
    return summary


def build_attribution_table(summary: pd.DataFrame) -> pd.DataFrame:
    attr = compute_attribution(summary)
    if attr.empty:
        return attr
    attr = attr.sort_values(
        by=["model", "condition", "language"],
        key=lambda col: _model_sort_key(col)
        if col.name == "model"
        else _lang_sort_key(col)
        if col.name == "language"
        else col,
    ).reset_index(drop=True)
    return attr


def build_side_by_side(summary: pd.DataFrame, attr: pd.DataFrame) -> pd.DataFrame:
    merged = summary.merge(
        attr[["model", "condition", "language", "LTI"]],
        on=["model", "condition", "language"],
        how="left",
    )
    merged["LTI"] = merged["LTI"].fillna(1.0)
    models = sorted(merged["model"].unique(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    rows = []
    for lang in [l for l in LANG_ORDER if l in merged["language"].unique()]:
        rec = {"language": lang}
        for model in models:
            sub = merged[(merged["model"] == model) & (merged["language"] == lang)]
            prefix = _model_family(model)
            if sub.empty:
                continue
            r = sub.iloc[0]
            rec[f"{prefix}_solved"] = f"{int(r['solved'])}/{int(r['tasks'])}"
            rec[f"{prefix}_SR"] = round(float(r["SR"]), 3)
            rec[f"{prefix}_CPT"] = round(float(r["CPT"]), 2)
            rec[f"{prefix}_TPC"] = round(float(r["TPC"]), 1)
            rec[f"{prefix}_retry"] = round(float(r["retry_rate"]), 2)
            rec[f"{prefix}_CPS"] = round(float(r["CPS"]), 1)
            rec[f"{prefix}_LTI"] = round(float(r["LTI"]), 3)
        rows.append(rec)
    return pd.DataFrame(rows)


def build_error_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    models = sorted(df["model"].unique(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    langs = [l for l in LANG_ORDER if l in df["language"].unique()]
    rows = []
    for model in models:
        for lang in langs:
            g = df[(df["model"] == model) & (df["language"] == lang)]
            if g.empty:
                continue
            err_counts = g["error_class"].value_counts().to_dict()
            rec = {"model": model, "language": lang}
            total_errs = 0
            for e in ERROR_CLASSES:
                c = int(err_counts.get(e, 0))
                rec[e] = c
                total_errs += c
            task_solved = g.groupby("task_id")["success_flag"].any()
            rec["total_errors"] = total_errs
            rec["unresolved_tasks"] = int((~task_solved).sum())
            rows.append(rec)
    return pd.DataFrame(rows)


def _mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    n = n01 + n10
    p_val = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return n10, n01, p_val


def build_paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    per_task = (
        df.groupby(["model", "language", "task_id"], as_index=False)
        .agg(
            solved=("success_flag", "any"),
            total_tokens=("total_tokens", "sum"),
            attempts=("attempt_index", "max"),
        )
    )
    models = sorted(per_task["model"].unique(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    rows = []

    for model in models:
        sub = per_task[per_task["model"] == model]
        en = sub[sub["language"] == "EN"].set_index("task_id")
        for lang in ("TL", "TA"):
            other = sub[sub["language"] == lang].set_index("task_id")
            common = en.index.intersection(other.index)
            if len(common) == 0:
                continue
            a = en.loc[common, "solved"].to_numpy(dtype=bool)
            b = other.loc[common, "solved"].to_numpy(dtype=bool)
            n_en_only, n_other_only, p_sr = _mcnemar_exact(a, b)

            tok_diff = other.loc[common, "total_tokens"].to_numpy() - en.loc[common, "total_tokens"].to_numpy()
            if np.any(tok_diff != 0):
                p_tok = float(wilcoxon(tok_diff).pvalue)
            else:
                p_tok = 1.0

            rows.append({
                "comparison": f"{_model_family(model)}: EN vs {lang}",
                "n_tasks": len(common),
                "A_only_pass": n_en_only,
                "B_only_pass": n_other_only,
                "mcnemar_p": round(p_sr, 4),
                "median_tok_diff_B_minus_A": round(float(np.median(tok_diff)), 1),
                "wilcoxon_tok_p": round(p_tok, 4),
            })

    if len(models) >= 2:
        m1, m2 = models[0], models[1]
        for lang in LANG_ORDER:
            s1 = per_task[(per_task["model"] == m1) & (per_task["language"] == lang)].set_index("task_id")
            s2 = per_task[(per_task["model"] == m2) & (per_task["language"] == lang)].set_index("task_id")
            common = s1.index.intersection(s2.index)
            if len(common) == 0:
                continue
            a = s1.loc[common, "solved"].to_numpy(dtype=bool)
            b = s2.loc[common, "solved"].to_numpy(dtype=bool)
            n1_only, n2_only, p_sr = _mcnemar_exact(a, b)

            tok_diff = s2.loc[common, "total_tokens"].to_numpy() - s1.loc[common, "total_tokens"].to_numpy()
            p_tok = float(wilcoxon(tok_diff).pvalue) if np.any(tok_diff != 0) else 1.0

            rows.append({
                "comparison": f"{lang}: {_model_family(m1)} vs {_model_family(m2)}",
                "n_tasks": len(common),
                "A_only_pass": n1_only,
                "B_only_pass": n2_only,
                "mcnemar_p": round(p_sr, 4),
                "median_tok_diff_B_minus_A": round(float(np.median(tok_diff)), 1),
                "wilcoxon_tok_p": round(p_tok, 4),
            })

    return pd.DataFrame(rows)


def build_fertility_vs_lti(attr: pd.DataFrame, fertility_path: str = DEFAULT_FERTILITY) -> pd.DataFrame:
    fert_file = Path(fertility_path)
    if not fert_file.exists() or attr.empty:
        return pd.DataFrame()
    fert = pd.read_csv(fert_file)
    agg = (
        fert.groupby("model", as_index=False)
        .agg(
            TA_mean_ratio=("TA/EN_ratio", "mean"),
            TA_min_ratio=("TA/EN_ratio", "min"),
            TA_max_ratio=("TA/EN_ratio", "max"),
            TL_mean_ratio=("TL/EN_ratio", "mean"),
            TL_min_ratio=("TL/EN_ratio", "min"),
            TL_max_ratio=("TL/EN_ratio", "max"),
            n_tokenizer_samples=("task_id", "nunique"),
        )
    )
    rows = []
    for _, r in attr.iterrows():
        fam = _model_family(r["model"])
        fmatch = agg[agg["model"] == fam]
        if fmatch.empty:
            continue
        fr = fmatch.iloc[0]
        lang = r["language"]
        if lang not in ("TA", "TL"):
            continue
        rows.append({
            "model": r["model"],
            "family": fam,
            "language": lang,
            "mean_fertility_ratio": round(float(fr[f"{lang}_mean_ratio"]), 2),
            "min_fertility_ratio": round(float(fr[f"{lang}_min_ratio"]), 2),
            "max_fertility_ratio": round(float(fr[f"{lang}_max_ratio"]), 2),
            "n_tokenizer_samples": int(fr["n_tokenizer_samples"]),
            "LTI": float(r["LTI"]),
            "token_share_%": float(r["token_share_%"]),
            "calls_share_%": float(r["calls_share_%"]),
            "fail_share_%": float(r["fail_share_%"]),
        })
    return pd.DataFrame(rows)


def run_stats(
    log_paths: list[str] | None = None,
    fertility_path: str = DEFAULT_FERTILITY,
    out_dir: str = DEFAULT_OUT_DIR,
    prefix: str = "pilot",
) -> dict[str, pd.DataFrame]:
    paths = log_paths or DEFAULT_LOGS
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_combined_logs(paths)
    summary = build_summary_table(df)
    attr = build_attribution_table(summary)
    side_by_side = build_side_by_side(summary, attr)
    errors = build_error_breakdown(df)
    paired = build_paired_tests(df)
    fert_lti = build_fertility_vs_lti(attr, fertility_path)

    n_label = f"n={int(summary['tasks'].max())}" if not summary.empty else "n=?"
    tables = {
        f"{prefix}_summary": summary,
        f"{prefix}_lti_attribution": attr,
        f"{prefix}_side_by_side": side_by_side,
        f"{prefix}_error_breakdown": errors,
        f"{prefix}_paired_tests": paired,
        f"{prefix}_fertility_vs_lti": fert_lti,
    }
    for name, table in tables.items():
        if not table.empty:
            table.to_csv(out_path / f"{name}.csv", index=False)

    print(f"=== Combined Summary ({n_label} per model/language, prefix={prefix}) ===")
    print(summary.to_string(index=False))

    print("\n=== Language Tax Index (LTI) & 3-Term Log Decomposition ===")
    print(attr.to_string(index=False))

    print("\n=== Side-by-Side: Qwen vs Gemma ===")
    print(side_by_side.to_string(index=False))

    print("\n=== Error Class Breakdown (E1-E8, all attempts) ===")
    print(errors.to_string(index=False))

    print(f"\n=== Paired Tests (McNemar exact / Wilcoxon signed-rank, {n_label}) ===")
    print(paired.to_string(index=False))

    if not fert_lti.empty:
        print("\n=== Phase 0 Tokenizer Fertility vs Empirical LTI ===")
        print(fert_lti.to_string(index=False))

    return tables


def main():
    parser = argparse.ArgumentParser(description="Compute summary, LTI attribution, and error stats.")
    parser.add_argument("--logs", nargs="+", default=DEFAULT_LOGS, help="Input JSONL log files.")
    parser.add_argument("--fertility", default=DEFAULT_FERTILITY, help="Phase 0 tokenizer fertility CSV.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for CSV tables.")
    parser.add_argument("--prefix", default="pilot", help="Output filename prefix (e.g., pilot or full50).")
    args = parser.parse_args()
    run_stats(args.logs, args.fertility, args.out_dir, args.prefix)


if __name__ == "__main__":
    main()
