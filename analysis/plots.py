import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stats import (
    DEFAULT_FERTILITY,
    DEFAULT_LOGS,
    ERROR_CLASSES,
    LANG_ORDER,
    MODEL_ORDER,
    build_attribution_table,
    build_error_breakdown,
    build_fertility_vs_lti,
    build_summary_table,
    load_combined_logs,
)

DEFAULT_FIG_DIR = "results/figures"

MODEL_LABELS = {
    "qwen2.5:7b-instruct": "Qwen 2.5 7B",
    "gemma2:9b": "Gemma 2 9B",
}
MODEL_COLORS = {
    "qwen2.5:7b-instruct": "#0072B2",  # Okabe-Ito blue
    "gemma2:9b": "#D55E00",            # Okabe-Ito vermilion
}
LANG_LABELS = {
    "EN": "English\n(EN)",
    "TL": "Tanglish\n(TL)",
    "TA": "Tamil\n(TA)",
}
COMPONENT_COLORS = {
    "Tokens/call (TPC)": "#56B4E9",
    "Calls/task (CPT)": "#E69F00",
    "Failures (1/SR)": "#CC79A7",
}
ERROR_COLORS = {
    "E1": "#332288",
    "E2": "#0072B2",
    "E3": "#56B4E9",
    "E4": "#009E73",
    "E5": "#F0E442",
    "E6": "#D55E00",
    "E7": "#CC79A7",
    "E8": "#999999",
}


def _apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _ordered_models(df: pd.DataFrame) -> list[str]:
    return sorted(df["model"].unique(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)


def plot_metrics_comparison(summary: pd.DataFrame, out_path: Path, prefix: str = "pilot") -> Path:
    models = _ordered_models(summary)
    langs = [l for l in LANG_ORDER if l in summary["language"].unique()]
    x = np.arange(len(langs))
    width = 0.36
    n_tasks = int(summary["tasks"].max()) if not summary.empty else 0

    specs = [
        ("SR", "Task Success Rate (SR)", (0, 1.14), lambda v: f"{v*100:.0f}%", "Success Rate"),
        ("CPT", "Mean Calls per Task (CPT)", (0, max(summary["CPT"].max() * 1.25, 2.0)), lambda v: f"{v:.2f}", "Calls / Task"),
        ("TPC", "Mean Tokens per Call (TPC)", (0, summary["TPC"].max() * 1.25), lambda v: f"{v:.0f}", "Tokens / Call"),
        ("CPS", "Cost per Success (CPS)", (0, summary["CPS"].max() * 1.25), lambda v: f"{v:.0f}", "Tokens / Solved Task"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    for ax, (col, title, ylim, fmt, ylabel) in zip(axes.flat, specs):
        for i, model in enumerate(models):
            vals = [
                float(summary[(summary["model"] == model) & (summary["language"] == l)][col].iloc[0])
                for l in langs
            ]
            offset = (i - (len(models) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=MODEL_COLORS.get(model, "#666666"),
                label=MODEL_LABELS.get(model, model),
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + (ylim[1] * 0.02),
                    fmt(v),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#222222",
                )

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([LANG_LABELS[l] for l in langs])
        ax.set_ylim(*ylim)
        ax.grid(axis="y", zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.045), ncol=len(models), frameon=False, fontsize=10.5)
    fig.suptitle(f"Tool-Calling Performance Across Languages (n = {n_tasks} tasks/lang)", fontsize=13.5, fontweight="bold", y=1.085)

    out_file = out_path / f"{prefix}_metrics_comparison.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_lti_decomposition(summary: pd.DataFrame, attr: pd.DataFrame, out_path: Path, prefix: str = "pilot") -> Path:
    models = _ordered_models(summary)
    non_en = [l for l in ("TL", "TA") if l in attr["language"].unique()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9), constrained_layout=True)

    # Panel A: LTI bar chart (baseline = 1.0)
    x = np.arange(len(non_en))
    width = 0.34
    for i, model in enumerate(models):
        vals = [
            float(attr[(attr["model"] == model) & (attr["language"] == l)]["LTI"].iloc[0])
            for l in non_en
        ]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=MODEL_COLORS.get(model, "#666666"),
            label=MODEL_LABELS.get(model, model),
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.05,
                f"{v:.2f}×",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#222222",
            )

    ax1.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=2, label="EN Parity (1.0×)")
    ax1.set_title("A. Language Tax Index (CPS / CPS_EN)", pad=8)
    ax1.set_ylabel("LTI (× English Cost per Success)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([LANG_LABELS[l] for l in non_en])
    ax1.set_ylim(0, max(attr["LTI"].max() * 1.25, 2.4))
    ax1.grid(axis="y", zorder=0)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left")

    # Panel B: Exact 3-term log(LTI) additive decomposition
    labels_b = []
    log_tpc_vals, log_cpt_vals, log_sr_vals, total_logs = [], [], [], []
    en_lookup = summary[summary["language"] == "EN"].set_index(["model", "condition"])
    for model in models:
        for lang in non_en:
            sub = summary[(summary["model"] == model) & (summary["language"] == lang)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            en = en_lookup.loc[(r["model"], r["condition"])]
            labels_b.append(f"{MODEL_LABELS.get(model, model).replace(' ', chr(10), 1)}\n[{lang}]")
            log_tpc_vals.append(math.log(r["TPC"] / en["TPC"]))
            log_cpt_vals.append(math.log(r["CPT"] / en["CPT"]))
            log_sr_vals.append(-math.log(r["SR"] / en["SR"]))
            total_logs.append(math.log(r["CPS"] / en["CPS"]))

    xb = np.arange(len(labels_b))
    pos_bottom = np.zeros(len(xb))
    neg_bottom = np.zeros(len(xb))
    for comp_name, vals in [
        ("Tokens/call (TPC)", log_tpc_vals),
        ("Calls/task (CPT)", log_cpt_vals),
        ("Failures (1/SR)", log_sr_vals),
    ]:
        arr = np.array(vals)
        bottoms = np.where(arr >= 0, pos_bottom, neg_bottom)
        ax2.bar(
            xb,
            arr,
            bottom=bottoms,
            width=0.58,
            color=COMPONENT_COLORS[comp_name],
            label=comp_name,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        pos_bottom = np.where(arr >= 0, pos_bottom + arr, pos_bottom)
        neg_bottom = np.where(arr < 0, neg_bottom + arr, neg_bottom)

    ax2.scatter(xb, total_logs, color="#111111", s=45, zorder=5, label="Total log(LTI)")
    for xi, tot in zip(xb, total_logs):
        ax2.text(xi, max(tot, pos_bottom[xi]) + 0.03, f"{tot:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.axhline(0.0, color="#444444", linewidth=0.9, zorder=2)
    ax2.set_title("B. Exact Additive Log-LTI Attribution", pad=8)
    ax2.set_ylabel("Contribution to log(LTI)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    y_min = min(neg_bottom.min() - 0.08, -0.08)
    y_max = max(pos_bottom.max() + 0.14, 0.9)
    ax2.set_ylim(y_min, y_max)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")

    fig.suptitle("Language Tax Index (LTI) & Mechanism Decomposition", fontsize=13.5, fontweight="bold", y=1.065)

    out_file = out_path / f"{prefix}_lti_decomposition.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_error_breakdown(errors: pd.DataFrame, out_path: Path, prefix: str = "pilot") -> Path:
    models = _ordered_models(errors)
    langs = [l for l in LANG_ORDER if l in errors["language"].unique()]
    active_errs = [e for e in ERROR_CLASSES if errors[e].sum() > 0]
    y_max = max(int(errors["total_errors"].max()) + 3, 10)

    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.7), sharey=True, constrained_layout=True)
    if len(models) == 1:
        axes = [axes]

    x = np.arange(len(langs))
    for ax, model in zip(axes, models):
        sub = errors[errors["model"] == model]
        bottom = np.zeros(len(langs))
        for e in active_errs:
            vals = np.array([int(sub[sub["language"] == l][e].iloc[0]) for l in langs])
            ax.bar(
                x,
                vals,
                bottom=bottom,
                width=0.55,
                color=ERROR_COLORS[e],
                label=e,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            bottom += vals

        for xi, tot, l in zip(x, bottom, langs):
            unres = int(sub[sub["language"] == l]["unresolved_tasks"].iloc[0])
            ax.text(
                xi,
                tot + 0.35,
                f"{int(tot)} err\n({unres} fail)",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#222222",
            )

        ax.set_title(MODEL_LABELS.get(model, model), pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([LANG_LABELS[l] for l in langs])
        ax.set_ylim(0, y_max)
        ax.grid(axis="y", zorder=0)

    axes[0].set_ylabel("Failed Tool-Call Attempts (all retries)")
    handles, labels = axes[0].get_legend_handles_labels()
    zero_errs = [e for e in ERROR_CLASSES if e not in active_errs]
    legend_title = (
        f"Error Class (active; {', '.join(zero_errs)} = 0)"
        if zero_errs
        else "Error Class"
    )
    fig.legend(
        handles,
        labels,
        title=legend_title,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.115),
        ncol=len(active_errs),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle("Error-Class Breakdown (E1–E8) by Model and Language", fontsize=13.5, fontweight="bold", y=1.185)

    out_file = out_path / f"{prefix}_error_breakdown.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_fertility_vs_lti(fert_lti: pd.DataFrame, out_path: Path, prefix: str = "pilot", n_tasks: int = 20) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)

    markers = {"TA": "o", "TL": "s"}
    label_placements = {
        ("qwen", "TA"): (0, 26, "center", "bottom"),
        ("gemma", "TA"): (56, 22, "left", "bottom"),
        ("qwen", "TL"): (64, -20, "left", "center"),
        ("gemma", "TL"): (-16, 78, "left", "bottom"),
    }
    for _, r in fert_lti.iterrows():
        color = MODEL_COLORS.get(r["model"], "#555555")
        marker = markers.get(r["language"], "o")
        x_val = r["mean_fertility_ratio"]
        y_val = r["LTI"]
        xerr = [[x_val - r["min_fertility_ratio"]], [r["max_fertility_ratio"] - x_val]]
        ax.errorbar(
            x_val,
            y_val,
            xerr=xerr,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=4,
            markersize=10.5,
            markeredgecolor="white",
            markeredgewidth=1.1,
            zorder=4,
        )
        dx, dy, ha, va = label_placements.get((r["family"], r["language"]), (10, 14, "left", "bottom"))
        ax.annotate(
            f"{MODEL_LABELS.get(r['model'], r['model'])} [{r['language']}]\n"
            f"Fertility: {x_val:.2f}× | LTI: {y_val:.2f}×",
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            ha=ha,
            va=va,
            color="#222222",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, alpha=0.75),
            zorder=5,
        )

    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
    ax.axvline(1.0, color="#555555", linestyle=":", linewidth=1.0, zorder=1)

    ax.set_xlabel("Phase 0 Tokenizer Fertility Ratio (mean & min–max, n = 2 sentences)")
    ax.set_ylabel(f"Empirical Language Tax Index (LTI, n = {n_tasks} tasks)")
    ax.set_title("Tokenizer Fertility vs. Empirical Language Tax Index (LTI)", pad=10)
    ax.set_xlim(0.65, max(fert_lti["max_fertility_ratio"].max() + 0.55, 7.2))
    ax.set_ylim(min(fert_lti["LTI"].min() - 0.25, 0.80), max(fert_lti["LTI"].max() + 0.35, 2.05))
    ax.grid(True, zorder=0)

    # Custom legend for marker shapes
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=8.5, label="Tamil (TA)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markersize=8.5, label="Tanglish (TL)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS["qwen2.5:7b-instruct"], markersize=8.5, label="Qwen 2.5 7B"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS["gemma2:9b"], markersize=8.5, label="Gemma 2 9B"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper left", fontsize=8.8)

    out_file = out_path / f"{prefix}_fertility_vs_lti.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def generate_all_plots(
    log_paths: list[str] | None = None,
    fertility_path: str = DEFAULT_FERTILITY,
    fig_dir: str = DEFAULT_FIG_DIR,
    prefix: str = "pilot",
) -> list[Path]:
    _apply_style()
    paths = log_paths or DEFAULT_LOGS
    out_path = Path(fig_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_combined_logs(paths)
    summary = build_summary_table(df)
    attr = build_attribution_table(summary)
    errors = build_error_breakdown(df)
    fert_lti = build_fertility_vs_lti(attr, fertility_path)
    n_tasks = int(summary["tasks"].max()) if not summary.empty else 0

    generated = [
        plot_metrics_comparison(summary, out_path, prefix=prefix),
        plot_lti_decomposition(summary, attr, out_path, prefix=prefix),
        plot_error_breakdown(errors, out_path, prefix=prefix),
    ]
    if not fert_lti.empty:
        generated.append(plot_fertility_vs_lti(fert_lti, out_path, prefix=prefix, n_tasks=n_tasks))

    for p in generated:
        print(f"Saved figure: {p}")
    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready comparison figures.")
    parser.add_argument("--logs", nargs="+", default=DEFAULT_LOGS, help="Input JSONL log files.")
    parser.add_argument("--fertility", default=DEFAULT_FERTILITY, help="Phase 0 tokenizer fertility CSV.")
    parser.add_argument("--fig-dir", default=DEFAULT_FIG_DIR, help="Output directory for PNG figures.")
    parser.add_argument("--prefix", default="pilot", help="Output filename prefix (e.g., pilot or full50).")
    args = parser.parse_args()
    generate_all_plots(args.logs, args.fertility, args.fig_dir, args.prefix)


if __name__ == "__main__":
    main()
