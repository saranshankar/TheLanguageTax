# TheLanguageTax

![Tasks](https://img.shields.io/badge/parallel_tasks-n%20%3D%2050-0072B2)
![Models](https://img.shields.io/badge/models-2%20(Qwen%202.5%207B%20%7C%20Gemma%202%209B)-D55E00)
![Languages](https://img.shields.io/badge/languages-EN%20%7C%20TA%20%7C%20TL-009E73)
![Episodes](https://img.shields.io/badge/episodes-300-555555)
![License](https://img.shields.io/badge/license-MIT-blue)

Multilingual LLM tool-calling agents rarely perform at English parity when prompted in non-Latin scripts. We call this compound reliability-and-efficiency gap the **Language Tax**: when high **tokenizer fertility** inflates prompt representation length (e.g., native Tamil script vs. English), models incur not only higher per-call token compute, but also more schema/value errors, extra retry turns, and lower end-to-end task completion. **TheLanguageTax** is an empirical evaluation benchmark and attribution harness measuring this gap across **English (`EN`)**, **native Tamil script (`TA`)**, and **Tanglish (`TL`, Latin-script code-mixed Tamil)** on single-turn function-calling tasks.

---

## Dataset & Benchmark Links

Our parallel evaluation set ([`data/processed/batch_50_parallel.jsonl`](data/processed/batch_50_parallel.jsonl)) contains **50 single-call tasks** derived from the **Berkeley Function Calling Leaderboard v4 (BFCL v4)** sample ([`data/processed/bfcl_sample_300_en.jsonl`](data/processed/bfcl_sample_300_en.jsonl)) with manually translated `TA` and `TL` prompts:

- **20 pilot tasks** from [`data/processed/pilot_20_parallel.jsonl`](data/processed/pilot_20_parallel.jsonl) (all `simple` single-call tasks).
- **30 additional non-overlapping tasks** sampled with `seed=42` (**18 `simple`** + **12 `multiple`** single-call tasks).

Each line is a JSON object with 8 keys:

`task_id` · `system_prompt` · `EN` · `TA` · `TL` · `gold_call` · `param_types` · `alias_map`

Direct links:
- Full 50-task benchmark: [`data/processed/batch_50_parallel.jsonl`](data/processed/batch_50_parallel.jsonl)
- 20-task pilot subset: [`data/processed/pilot_20_parallel.jsonl`](data/processed/pilot_20_parallel.jsonl)
- Source BFCL v4 300-task pool: [`data/processed/bfcl_sample_300_en.jsonl`](data/processed/bfcl_sample_300_en.jsonl)

---

## Workflow & Harness Architecture

```mermaid
flowchart LR
    A["Parallel Prompt\n(EN / TA / TL)"] --> B["Ollama Inference\n(T4 GPU, temp=0.0, seed=42)"]
    B --> C["harness/loop.py\nparse_tool_call\n(strip markdown fences)"]
    C --> D["harness/validator.py\nE1–E8 Taxonomy +\nE5 ASCII/non-ASCII alias rule"]
    D -- "Fail (attempt < 3)\nlanguage-neutral feedback" --> B
    D -- "Pass or attempt = 3" --> E["JSONL Logs\n(results/logs/)"]
    E --> F["analysis/stats.py\n& analysis/plots.py"]
```

1. **Inference (`harness/runner.py`)**: Sends each `(task_id, language)` episode to Ollama (`temperature=0.0`, `seed=42`, `num_predict=512`) on a T4 GPU.
2. **Robust Parsing (`harness/loop.py`)**: `parse_tool_call` strips markdown code fences (```` ```json ... ``` ````) and uses `json.JSONDecoder().raw_decode` to extract the first valid JSON object even when models append trailing prose.
3. **Deterministic Validation (`harness/validator.py`)**: Evaluates each parsed call against `gold_call` with up to **3 attempts** per episode (appending identical language-neutral error feedback on retries) using the `E1`–`E8` taxonomy:
   - `E1`: Wrong function name
   - `E2`: Missing required parameter(s)
   - `E3`: Unexpected extra parameter(s)
   - `E4`: Wrong parameter type
   - `E5`: Value-language mismatch (**non-ASCII** alias match, e.g., Tamil script, fails with `E5`; **ASCII** alias match, e.g., `"Denver, CO"`, `"en"`, `"English"`, is accepted as an equivalent valid value)
   - `E6`: Wrong semantic value
   - `E7`: Malformed JSON / invalid arguments object
   - `E8`: No tool call detected
4. **Metrics & Attribution (`analysis/metrics.py`, `analysis/stats.py`, `analysis/plots.py`)**: Computes Success Rate (`SR`), Calls per Task (`CPT`), Tokens per Call (`TPC`), Retry Rate, and Cost per Success ($\text{CPS} = \text{total tokens} / \text{solved tasks}$), plus paired McNemar exact tests (binary success) and Wilcoxon signed-rank tests (per-task tokens).

### Language Tax Index (LTI) & Exact 3-Term Log Decomposition

Relative to the English baseline of the same model and condition, the **Language Tax Index (LTI)** is defined as:

$$\text{LTI}(L) = \frac{\text{CPS}(L)}{\text{CPS}(\text{EN})}$$

Because $\text{CPS} = \frac{\text{TPC} \times \text{CPT}}{\text{SR}}$, $\log(\text{LTI})$ admits an exact additive three-term decomposition:

$$\log(\text{LTI}) = \Delta\log(\text{TPC}) + \Delta\log(\text{CPT}) - \Delta\log(\text{SR})$$

where:
- $\Delta\log(\text{TPC}) = \log\!\left(\frac{\text{TPC}(L)}{\text{TPC}(\text{EN})}\right)$ captures **tokenization / verbosity inflation** per call,
- $\Delta\log(\text{CPT}) = \log\!\left(\frac{\text{CPT}(L)}{\text{CPT}(\text{EN})}\right)$ captures **extra retry turns** per task, and
- $-\Delta\log(\text{SR}) = -\log\!\left(\frac{\text{SR}(L)}{\text{SR}(\text{EN})}\right)$ captures **unresolved task failures**.

---

## Repository Structure

```text
TheLanguageTax/
├── configs/
│   └── models.yaml
├── data/
│   ├── datasheet.md
│   ├── sample_bfcl.py
│   ├── raw/                             # BFCL v4 source questions & answers
│   └── processed/
│       ├── bfcl_sample_300_en.jsonl
│       ├── pilot_20.jsonl
│       ├── pilot_20_en.jsonl
│       ├── pilot_20_parallel.jsonl
│       └── batch_50_parallel.jsonl      # Full 50-task EN/TA/TL benchmark
├── harness/
│   ├── logger.py
│   ├── loop.py                          # K=3 retry loop & fence-safe JSON parser
│   ├── runner.py                        # Ollama evaluation runner
│   └── validator.py                     # E1–E8 validator with E5 alias rule
├── analysis/
│   ├── metrics.py                       # SR, CPT, TPC, CPS & log-LTI identity
│   ├── stats.py                         # Summary, errors, paired tests, CSV export
│   ├── plots.py                         # 300 DPI matplotlib figures
│   └── tokenizer_study.py               # Phase 0 tokenizer fertility study
├── results/
│   ├── phase0_pilot.csv
│   ├── logs/
│   │   ├── dry_run_test.jsonl
│   │   ├── pilot_en_clean.jsonl         # Qwen 2.5 7B pilot (EN, n=20)
│   │   ├── pilot_tatl_final.jsonl       # Qwen 2.5 7B pilot (TA/TL, n=20)
│   │   ├── batch30_qwen.jsonl           # Qwen 2.5 7B batch (EN/TA/TL, n=30)
│   │   ├── pilot_gemma2_9b.jsonl        # Gemma 2 9B pilot (EN/TA/TL, n=20)
│   │   └── batch30_gemma2_9b.jsonl      # Gemma 2 9B batch (EN/TA/TL, n=30)
│   ├── tables/
│   │   ├── pilot_*.csv                  # n=20 pilot tables
│   │   └── full50_*.csv                 # n=50 full benchmark tables
│   └── figures/
│       ├── pilot_*.png                  # n=20 pilot figures
│       └── full50_*.png                 # n=50 full benchmark figures
├── LICENSE
├── README.md
├── reproduce.sh
└── requirements.txt
```

---

## Results & Analysis (`n = 50` Full Benchmark)

All tables below are generated directly from the combined 5 evaluation logs (300 episodes, 404 total tool-call attempts: 210 Qwen, 194 Gemma).

### Key Findings

- **Qwen 2.5 7B:** Tamil (`TA`) incurs a **1.628× LTI** (`CPS`: `443.8 → 722.7`; `SR`: `48/50 → 41/50`, McNemar exact `p = 0.0156`; median `+75.0` tokens/task, Wilcoxon `p < 0.0001`; `E6` semantic errors surge **`7 → 26`**). The log-LTI tax splits across **token inflation (`39.1%`)**, **unresolved failures (`32.3%`)**, and **extra retries (`28.5%`)**. By contrast, Tanglish (`TL`) stays near English parity (**`1.005× LTI`**, `46/50` solved, McNemar `p = 0.5000`).
- **Gemma 2 9B:** Holds accuracy nearly flat across all three languages (`47/50` on `EN` → `46/50` on `TL` and `TA`, McNemar `p = 1.0000`) with a modest **`1.208× LTI`** on `TA` (median `+26.5` tokens/task, Wilcoxon `p < 0.0001`), driven mostly by efficiency (**tokens `46.9%`**, **retries `41.7%`**) rather than failures (`11.4%`)—consistent with its much lower Phase 0 Tamil tokenizer fertility (`1.98×` vs. Qwen's `5.08×`).

### Combined Summary (`results/tables/full50_summary.csv`)

| Model | Condition | Language | Tasks | Solved | SR | CPT | TPC | Retry Rate | CPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | `baseline` | `EN` | 50 | 48 | 0.96 | 1.34 | 318.0 | 0.28 | 443.8 |
| `qwen2.5:7b-instruct` | `baseline` | `TL` | 50 | 46 | 0.92 | 1.32 | 311.0 | 0.24 | 446.2 |
| `qwen2.5:7b-instruct` | `baseline` | `TA` | 50 | 41 | 0.82 | 1.54 | 384.8 | 0.36 | 722.7 |
| `gemma2:9b` | `baseline` | `EN` | 50 | 47 | 0.94 | 1.22 | 340.5 | 0.14 | 441.9 |
| `gemma2:9b` | `baseline` | `TL` | 50 | 46 | 0.92 | 1.34 | 343.0 | 0.24 | 499.7 |
| `gemma2:9b` | `baseline` | `TA` | 50 | 46 | 0.92 | 1.32 | 372.0 | 0.22 | 533.7 |

### Language Tax Index & 3-Term Log Decomposition (`results/tables/full50_lti_attribution.csv`)

| Model | Condition | Language | LTI | `log(LTI)` | Token Share (%) | Calls Share (%) | Fail Share (%) | Identity Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | `baseline` | `TL` | 1.005 | 0.0053 | -418.6 | -283.4 | 802.0 | 0.0 |
| `qwen2.5:7b-instruct` | `baseline` | `TA` | 1.628 | 0.4875 | 39.1 | 28.5 | 32.3 | 0.0 |
| `gemma2:9b` | `baseline` | `TL` | 1.131 | 0.1229 | 6.2 | 76.3 | 17.5 | 0.0 |
| `gemma2:9b` | `baseline` | `TA` | 1.208 | 0.1888 | 46.9 | 41.7 | 11.4 | 0.0 |

> *Note: On Qwen `TL`, percentage shares have large magnitude solely because the denominator $\log(\text{LTI}) = 0.0053$ is near zero (`LTI = 1.005×`, near exact English parity).*

### Error-Class Breakdown, `E1`–`E8` (`results/tables/full50_error_breakdown.csv`)

| Model | Language | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | Total Errors | Unresolved Tasks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct` | `EN` | 0 | 10 | 0 | 1 | 0 | 7 | 0 | 1 | 19 | 2 |
| `qwen2.5:7b-instruct` | `TL` | 0 | 5 | 0 | 2 | 0 | 13 | 0 | 0 | 20 | 4 |
| `qwen2.5:7b-instruct` | `TA` | 0 | 6 | 1 | 3 | 0 | 26 | 0 | 0 | 36 | 9 |
| `gemma2:9b` | `EN` | 0 | 0 | 1 | 3 | 0 | 10 | 0 | 0 | 14 | 3 |
| `gemma2:9b` | `TL` | 0 | 1 | 3 | 4 | 0 | 12 | 1 | 0 | 21 | 4 |
| `gemma2:9b` | `TA` | 0 | 1 | 2 | 4 | 0 | 13 | 0 | 0 | 20 | 4 |

### Paired Statistical Tests (`results/tables/full50_paired_tests.csv`)

| Comparison | `n` | A-only Pass | B-only Pass | McNemar `p` | Median Token Diff (B − A) | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen: EN vs TL` | 50 | 2 | 0 | 0.5000 | 3.0 | 0.0634 |
| `qwen: EN vs TA` | 50 | 7 | 0 | **0.0156** | +75.0 | **< 0.0001** |
| `gemma: EN vs TL` | 50 | 1 | 0 | 1.0000 | +3.5 | **0.0004** |
| `gemma: EN vs TA` | 50 | 1 | 0 | 1.0000 | +26.5 | **< 0.0001** |
| `EN: qwen vs gemma` | 50 | 1 | 0 | 1.0000 | +15.0 | 0.0781 |
| `TL: qwen vs gemma` | 50 | 2 | 2 | 1.0000 | +16.5 | **0.0007** |
| `TA: qwen vs gemma` | 50 | 2 | 7 | 0.1797 | -33.0 | **0.0039** |

### Publication Figures

![Metrics Comparison (n=50)](results/figures/full50_metrics_comparison.png)

![LTI and 3-Term Log Decomposition (n=50)](results/figures/full50_lti_decomposition.png)

![Error Class Breakdown (n=50)](results/figures/full50_error_breakdown.png)

![Tokenizer Fertility vs Empirical LTI (n=50)](results/figures/full50_fertility_vs_lti.png)

---

## How to Reproduce

### 1. Install dependencies
```bash
git clone https://github.com/saranshankar/TheLanguageTax.git
cd TheLanguageTax
pip install -r requirements.txt
```

### 2. Regenerate `n = 50` tables and figures from the pushed logs
```bash
LOG_ARGS="results/logs/pilot_en_clean.jsonl results/logs/pilot_tatl_final.jsonl results/logs/batch30_qwen.jsonl results/logs/pilot_gemma2_9b.jsonl results/logs/batch30_gemma2_9b.jsonl"

python -m analysis.stats --logs $LOG_ARGS --prefix full50
python -m analysis.plots --logs $LOG_ARGS --prefix full50
```

### 3. Run the validator unit tests
```bash
python harness/validator.py
```

### 4. Re-run Ollama evaluation on `batch_50_parallel.jsonl`
Requires a running [Ollama](https://ollama.com/) server with the target model pulled (e.g., `ollama pull qwen2.5:7b-instruct` or `ollama pull gemma2:9b`):

```bash
python -c "from harness.runner import run_pilot; run_pilot('data/processed/batch_50_parallel.jsonl', 'results/logs/run_qwen.jsonl', 'qwen2.5:7b-instruct', languages=('EN', 'TA', 'TL'))"
```

---

## Citation & License

```bibtex
@misc{sarans2026thelanguagetax,
  title        = {TheLanguageTax: Measuring and Decomposing the Multilingual Cost of LLM Tool-Calling Agents},
  author       = {Saran S},
  year         = {2026},
  howpublished = {\url{https://github.com/saranshankar/TheLanguageTax}},
  note         = {50-task EN/TA/TL parallel BFCL v4 benchmark and attribution harness}
}
```

Released under the [MIT License](LICENSE).
