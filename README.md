# MM-TSFlib-revised

Official audit and reproduction codebase for:

> **Confounded Seasonal Priors and the Capacity Illusion: An Audit and Re-evaluation of Multimodal Time-Series Forecasting on Time-MMD**  
> Ching-Wei (Jimwell) Huang

Built on top of [AdityaLab/MM-TSFlib](https://github.com/AdityaLab/MM-TSFlib) (commit `e789ce7`), this repository isolates why the reported $>15\%$ (up to $40\%$) multimodal MSE reductions on Time-MMD do not reflect genuine textual gains:

1. **Undisclosed seasonal prior (`prior_history_avg`, $\mathbf{B}$):** Across 22 backbones, 8 domains, 4 horizons, and 3 seeds ($1{,}962$ paired runs), injecting $\mathbf{B}$ alone without text improves MSE by $+5.4\%$ ($1662\text{--}300$) and beats the full multimodal model on $16/22$ backbones. Replacing real text with empty strings shifts mean MSE by $-0.03\%$ (median $+0.001\%$, descriptive $p = 0.21$).
2. **Capacity illusion ($G_\psi(\mathbf{0}, \mathbf{A})$):** Removing $\mathbf{B}$ and horizon normalization ($\mathrm{norm}_H$) under residual (`fitResidual`) and joint (`fitFull`) MLP fusion shows that extra numerical capacity on lookback $\mathbf{A}$ lowers MSE by $+8.3\%$ ($1303\text{--}409$) without reading text, leaving net text effects of $-1.2\%$ (`fitResidual`) and $-1.6\%$ (`fitFull`).

All upstream library directories (`exp/`, `models/`, `data_provider/`, `utils/`, `layers/`) remain **byte-identical** to upstream commit `e789ce7`, verifiable via:

```bash
git diff --exit-code e789ce7 -- exp/ models/ data_provider/ utils/ layers/
```

---

## 1. Environment & Data Setup

This repository uses **[uv](https://docs.astral.sh/uv/)** with Python `3.11` (`pyproject.toml` and `uv.lock`). The upstream `environment.txt` is retained solely as a historical record and is not directly installable.

```bash
uv sync
```

- **PyTorch / CUDA index:** `pyproject.toml` pins `torch==2.7.1` from the PyTorch `cu128` index (required for RTX 50-series `sm_120` GPUs). For older CUDA toolkits or CPU-only setups, adjust `[tool.uv.sources]` in `pyproject.toml` while keeping `numpy==1.23.5` and `pandas==1.5.3` pinned (legacy code relies on `np.Inf` and positional `DataFrame.drop` axes).
- **Preprocessed data:** The 8 evaluated domains (`Algriculture`, `Climate`, `Economy`, `Energy`, `Public_Health`, `Security`, `SocialGood`, `Traffic`) are included under `./data/`. Following the paper, the `.rar`-archived `Environment` domain is excluded.
- **Language model weights:** Training runs default to frozen `BERT` static input embeddings (`--llm_model BERT --use_fullmodel 0`) and download `bert-base-uncased` from Hugging Face automatically on first run (no Hugging Face token required).

---

## 2. Minimal Reproduction Path for the Main Tables

Choose the level of reproduction that fits your time and compute budget:

### Path 1 — Instant Verification from Precomputed Runs (~5 seconds, No GPU)

All $23{,}608$ completed paper runs (`exp_tag="main"` with $23{,}544$ rows + `exp_tag="repro"` with $64$ rows) are packaged in `artifacts/runs_paper.jsonl.gz`. Reproduce **Table 1**, **Table 2**, and **Figure 1** directly:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.paper_tables \
  --results_log artifacts/runs_paper.jsonl.gz \
  --exp_tag main \
  --fig_out fig_main_summary.pdf
```

To regenerate the detailed Markdown breakdown tables (Appendix Tables C1–C2 and Appendix Table B5):

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.summarize_results --exp exp1 --exp_tag main --results_log artifacts/runs_paper.jsonl.gz
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.summarize_results --exp exp2 --exp_tag main --results_log artifacts/runs_paper.jsonl.gz
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.summarize_results --exp repro --exp_tag repro --results_log artifacts/runs_paper.jsonl.gz
```

*(By default, `summarize_results` writes into `notes/summary_exp1.md`, `notes/summary_exp1_detail.md`, `notes/summary_exp2.md`, and `notes/summary_exp2_detail.md`; pass `--output` and `--detail_output` to write elsewhere.)*

### Path 2 — Pipeline Sanity Checks (~1 minute)

Verify tensor shapes, scaling parity, look-ahead alignment, Exp 1 runtime ablation patches, Exp 2 `fitResidual` freezing, and checkpoint round-trips (77 checks, no full training):

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.sanity_checks --models DLinear iTransformer
```

### Path 3 — Fast End-to-End Subset Retraining (~5–15 minutes, 1 GPU)

Retrain a compact 60-job subset covering a non-RevIN model (`DLinear`), a RevIN model (`iTransformer`), prior/shift-heavy domains (`Algriculture`, `Economy`), and a defect-free domain (`Traffic`) at horizon `H=6`, seed `2021`:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.run_matrix \
  --exp_tag mini \
  --datasets Algriculture Economy Traffic \
  --models DLinear iTransformer \
  --horizons 6 \
  --seeds 2021 \
  --workers 4 \
  --prune_checkpoints

PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.paper_tables \
  --results_log notes/results/runs.jsonl \
  --exp_tag mini
```

### Path 4 — Full Matrix Retraining from Scratch (Table 1 & Table 2, 19,620 Jobs)

Re-run all 8 domains × 22 backbones × 4 paper horizons × 3 seeds (`2021–2023`) × 10 variants (`1,962` complete cells; `19,620` jobs total) and recompute the main tables and figure:

```bash
uv run python -m revised_exp.run_matrix \
  --exp_tag main \
  --workers 8 \
  --threads_per_job 2 \
  --prune_checkpoints

PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.paper_tables \
  --results_log notes/results/runs.jsonl \
  --exp_tag main \
  --fig_out fig_main_summary.pdf

PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.summarize_results --exp exp1 --exp_tag main
PYTHONDONTWRITEBYTECODE=1 uv run python -m revised_exp.summarize_results --exp exp2 --exp_tag main
```

**Operational notes for `run_matrix`:**
- **Disk usage:** Always keep `--prune_checkpoints` enabled for full runs (retaining checkpoints for all 22 backbones requires ~600 GB).
- **Resumable & pausable:** Completed `exp_id`s in `notes/results/runs.jsonl` are automatically skipped on restart. To pause gracefully without losing in-flight jobs, create `notes/raw/<exp_tag>/PAUSE`, wait for the driver to exit, then delete it and re-run.
- **Model overrides & skips:** `run_matrix.py` automatically runs `ETSformer` on CPU (avoiding an upstream CUDA indexing bug), applies the non-tuned overrides documented in Appendix Table B3 (`ETSformer`, `MICN`, `SegRNN`, `LightTS`, `TimeMixer`, `TimesNet`), and skips the unsupported cells listed in Appendix Table B4 (`Koopa`, `LightTS`, `Pyraformer`) across all variants to preserve complete pairing.

---

## 3. Paper Tables & Figures Mapping

| Paper Artifact | Reproduction Command | Output |
| :--- | :--- | :--- |
| **Table 1** (`tab:exp1_summary`) & **Table 2** (`tab:domain`) | `uv run python -m revised_exp.paper_tables --results_log artifacts/runs_paper.jsonl.gz --exp_tag main` *(or `--results_log notes/results/runs.jsonl` after Path 4)* | Markdown tables printed to stdout (and optional `--md_out`) |
| **Figure 1** (`fig:main_summary`) | Add `--fig_out fig_main_summary.pdf` (and optional `--fig_png fig_main_summary.png`) to `revised_exp.paper_tables` | Vector PDF / 300-DPI PNG |
| **Appendix Table B5** (`tab:repro_health`, Health US DLinear, $n=4$ seeds) | `SEEDS="2021 2022 2023 2024" bash scripts/repro_health_dlinear.sh` then `uv run python -m revised_exp.summarize_results --exp repro --exp_tag repro` | `notes/summary_exp1.md` (`AUTO:repro_repro`) |
| **Appendix Table C1** (`tab:exp1_full`, 22-backbone Exp 1) | `uv run python -m revised_exp.summarize_results --exp exp1 --exp_tag main` | `notes/summary_exp1.md` & `notes/summary_exp1_detail.md` |
| **Appendix Table C2** (`tab:exp2_full`, 22-backbone Exp 2) | `uv run python -m revised_exp.summarize_results --exp exp2 --exp_tag main` | `notes/summary_exp2.md` & `notes/summary_exp2_detail.md` |

---

## 4. Experiment Variants & Repository Structure

### Variant Mapping (Appendix Table B1)

| Main-text Label | `--fusion_mode` | `--ablation_mode` | Logged `mode` | Formulation |
| :--- | :--- | :--- | :--- | :--- |
| Unimodal | `legacy` | `unimodal` | `legacy_unimodal` | $f_{\theta_{\text{uni}}}(\mathbf{A})$ ($w=0$) |
| Prior only | `legacy` | `prior_only` | `legacy_prior_only` | $(1-w)f_{\theta_{\text{multi}}}(\mathbf{A}) + w\mathbf{B}$ |
| Text only (no $\mathbf{B}$) | `legacy` | `text_only` | `legacy_text_only` | $(1-w)f_{\theta_{\text{multi}}}(\mathbf{A}) + w\,\mathrm{norm}_H(G_\phi(\text{text}))$ |
| Empty-text, no $\mathbf{B}$ | `legacy` | `text_null` | `legacy_text_null` | `legacy_text_only` with $\tau = \emptyset$ |
| Original Full | `legacy` | `full` | `legacy_full` | $(1-w)f_{\theta_{\text{multi}}}(\mathbf{A}) + w(\mathbf{B} + \mathrm{norm}_H(G_\phi(\text{text})))$ |
| Empty-text Full | `legacy` | `full_null` | `legacy_full_null` | `legacy_full` with $\tau = \emptyset$ |
| fitResidual (stage 1 / stage 2) | `fit_residual` | `full` | `fit_residual_stage1`, `fit_residual` | $f_{\text{frozen}}(\mathbf{A}) + G_\psi(\mathrm{concat}(\text{text}, \mathbf{A}))$ |
| fitResidual zero-text | `fit_residual` | `zero_text` | `fit_residual_zero_text` | $f_{\text{frozen}}(\mathbf{A}) + G_\psi(\mathrm{concat}(\mathbf{0}, \mathbf{A}))$ |
| fitFull | `fit_full` | `full` | `fit_full` | Jointly trained $f(\mathbf{A}) + G_\psi(\mathrm{concat}(\text{text}, \mathbf{A}))$ |
| fitFull zero-text | `fit_full` | `zero_text` | `fit_full_zero_text` | Jointly trained $f(\mathbf{A}) + G_\psi(\mathrm{concat}(\mathbf{0}, \mathbf{A}))$ |

### Added / Modified Directories

- `revised_exp/`: Runtime ablation patches (`legacy_ablation.py`), revised trainers (`exp_fit_residual.py`, `exp_fit_full.py`, `trainer.py`), unique setting IDs (`setting.py`), JSONL logging (`results_logger.py`), parallel matrix runner (`run_matrix.py`), 77-check suite (`sanity_checks.py`), and table/figure generators (`paper_tables.py`, `summarize_results.py`).
- `revised_models_common/`: Shared backbone wrapper, masked-mean frozen BERT encoder (`text_encoder.py`), and zero-output-initialized residual MLP head (`text_head.py`).
- `revised_models_fitResidual/`, `revised_models_fitFull/`: Unified single-module wrappers for stage-2 frozen-backbone residual fitting and joint fitting.
- `artifacts/`: Precomputed compressed paper run archive (`runs_paper.jsonl.gz`).
- `scripts/`: Single-domain shell helpers (`exp1_attribution.sh`, `exp2_reproduction.sh`, `repro_health_dlinear.sh`) alongside upstream `week_health.sh`.

---

## 5. Known Upstream Quirks

- **`./data/Algriculture` directory name:** Preserved verbatim from upstream `MM-TSFlib`; pass `--root_path ./data/Algriculture` without a trailing slash.
- **`--freq` is omitted (defaults to `h`):** Under `pandas==1.5.3`, `--freq w` raises a `TypeError` in `default_collate` because `WeekOfYear` returns a `UInt32` array. All experiments follow upstream `scripts/week_health.sh` and omit `--freq`.
- **`PYTHONDONTWRITEBYTECODE=1`:** Upstream commits track `__pycache__/*.pyc` files; setting this variable before direct Python invocations prevents dirtying `git status` (`run_matrix.py` sets it automatically for worker subprocesses).
- **Shared Category-2 protocol defects:** Upstream `drop_last=True` on validation/test splits, Security having $<32$ validation windows, Economy descending year order, Climate text misalignment, and 1,024-token truncation are deliberately left unmodified so all variants share an identical evaluation protocol (detailed in Appendix C of the paper).

---

## 6. Citation, Upstream Credit & License

If you use `MM-TSFlib-revised` or the audit findings in your work, please cite:

```bibtex
@misc{huang2026confounded,
  title  = {Confounded Seasonal Priors and the Capacity Illusion: An Audit and Re-evaluation of Multimodal Time-Series Forecasting on Time-MMD},
  author = {Huang, Ching-Wei},
  year   = {2026},
  note   = {Code available at \url{https://github.com/jimwellh/MM-TSFlib-revised}}
}
```

This repository builds upon **Time-MMD / MM-TSFlib** and **Time-Series-Library** ([MIT License](LICENSE)):

```bibtex
@misc{liu2024timemmd,
  title         = {Time-MMD: A New Multi-Domain Multimodal Dataset for Time Series Analysis},
  author        = {Haoxin Liu and Shangqing Xu and Zhiyuan Zhao and Lingkai Kong and Harshavardhan Kamarthi and Aditya B. Sasanur and Megha Sharma and Jiaming Cui and Qingsong Wen and Chao Zhang and B. Aditya Prakash},
  year          = {2024},
  eprint        = {2406.08627},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```
