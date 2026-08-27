# Detecting Prompt Defects in Code Generation Benchmarks

This repository contains the code and data for studying how three types of prompt mutations affect code generation models, and how well those mutations can be automatically detected.

## Mutation Types

| Label | Name | Description |
|-------|------|-------------|
| **LV** | Lexical Vagueness | Ambiguous or imprecise word choices that obscure the intended behavior |
| **SF** | Style/Formatting | Changes to surface form (e.g., spacing, phrasing) without semantic change |
| **US** | Underspecification | Missing constraints, edge cases, or output requirements |
| **CLEAN** | Original | Unmodified benchmark prompt |

Mutations are applied to three benchmarks: **HumanEval**, **MBPP**, and **LiveCodeBench**.

---

## Setup

### Requirements

Python 3.10+ and CUDA-capable GPU(s) are required for local model experiments.

```bash
pip install -r requirements.txt
```

### API Keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
# then edit .env:
#   OPENAI_API_KEY=sk-...
#   ANTHROPIC_API_KEY=sk-ant-...
```

All API-based scripts load `.env` automatically at startup (`load_env.py`), so keys don't need to be exported into the shell. `.env` is gitignored — never commit it.

---

## Repository Structure

```
.
├── datasets/                  # Base benchmark datasets
│   ├── humanEval/             # HumanEval original + 3 mutation variants
│   ├── mbpp/                  # MBPP original + 3 mutation variants
│   ├── livecodebench/         # LiveCodeBench original + 3 mutation variants
│   └── get_livecodebench.py   # Script to download LiveCodeBench from HuggingFace
│
├── mutations/                 # Mutated datasets with test cases appended
│                              # (used as input to inference scripts)
│
├── data_split.py               # Shared problem-disjoint train/val split (see below)
├── load_env.py                 # .env loader used by all API-based scripts
│
├── inference_results/                    # All classifier results live here
│   ├── qwen_linear_classifier_outputs/   # Frozen-encoder + linear head results (seed42/, seed123456/)
│   ├── qwen_lora_classifier_outputs/     # LoRA classifier results (seed42/, seed123456/)
│   ├── qwen_full_classifier_outputs/     # Full fine-tune classifier results (seed42/, seed123456/)
│   └── api_classifier_results/           # Prompting-based classifier results
│       ├── zero_shot/
│       │   ├── claude/                    # Claude zero-shot classifier results
│       │   └── gpt/                       # GPT-5-mini zero-shot classifier results
│       └── few_shot/
│           ├── claude/                    # Claude few-shot classifier results
│           └── gpt/                       # GPT-5-mini few-shot classifier results
├── figures/                    # Generated plots and visualizations
│
└── judge_output/               # Mutation-judge outputs
```

Note: `inference_results/` previously also held Stage-2 code-generation outputs (`small_models/`, `large_models/`, `claude/`, `api/`, `all_metrics.csv`) for a separate code-generation-robustness study sharing this codebase's mutation infrastructure. That data has been consolidated into that study's own repository and removed here to keep this repo scoped to prompt-defect classification.

Each classifier output directory holds `run_*.log` (training/inference log), `summary.json` or a printed classification report, and — for the three GPU-trained classifiers — `best_*.pt` (checkpoint; full-fine-tune checkpoints are ~5.8GB and gitignored), `embeddings.npy`/`labels.npy` (full-dataset embeddings used for t-SNE/PCA), and `pca.png`/`tsne.png`.

---

## Data splitting (important — read before rerunning anything)

All classifiers — trainable and prompting-based alike — use a **problem-disjoint** train/val split, implemented once in `data_split.py` and imported by every training/inference script rather than reimplemented per script.

- **Grouping**: every mutation is generated from an original description, so records are grouped by that original description's *text* (matched via each mutant's stored `original_prompt` field) rather than by `task_id`. This matters because 4 original descriptions in MBPP are exact duplicates of another original under a *different* `task_id` (verified by direct inspection of `datasets/mbpp/mbpp.jsonl`); grouping by text merges them into one group so a duplicate original can't land in train while its twin lands in val.
- **Stratification**: within the grouping constraint, the split is stratified by benchmark and difficulty (LiveCodeBench's native easy/medium/hard rating; a within-benchmark solution-length tercile for HumanEval/MBPP, which report no difficulty score) so class and difficulty composition stay balanced.
- **No separate held-out test set**: the split is 80/20 train/val. The validation split is used both for model selection (early stopping) and for the metrics reported in the paper — there is no further, separate test set.
- **Few-shot exemplars**: the few-shot prompting classifiers draw their in-context examples from the *train* side of this same split, so an exemplar can never be a mutant sibling (or exact-duplicate original) of a test item.

An earlier version of this pipeline used a flat random shuffle with no grouping, which allowed near-duplicate leakage between train and val (a mutant of a problem in train, its CLEAN original in val, or vice versa). All results in this repository are from the corrected, problem-disjoint split.

---

## Pipeline

### Stage 1 — Generate Mutations

Mutate benchmark prompts using GPT-5-mini via the OpenAI Batch API.

```bash
python generate_mutants.py
```

Pre-generated mutations are already included in `datasets/` and `mutations/`. Skip this step to use the existing data.

**Judge mutations** (validate that mutated prompts remain semantically valid):
```bash
python mutation_judge.py --inputFile <mutated.jsonl> --outputDir judge_output/
```

Note: evaluating code-generation *models* (rather than the defect classifier) on these mutations — pass@1 impact of LV/SF/US mutations across local open-source and API models — is a separate code-generation-robustness study sharing this mutation infrastructure. Its results and driver scripts (`main_inference.py`, `openai_api_inference.py`, `claude_inference.py`) have been removed from this repo and consolidated into that study's own repository. This repo is scoped to prompt-defect classification (Stage 2+).

### Stage 2 — Train / Run Classifiers

Train a classifier to detect mutation type from the prompt text alone. All classifiers use the problem-disjoint split described above (seed + `--val_split 0.2`) for a fair, apples-to-apples comparison.

**Embedding-based classifiers (local, GPU required).** Each takes an optional seed (default 42) and GPU index (default 0):
```bash
bash run_classifier.sh      [seed] [gpu]   # frozen Qwen2.5-Coder-1.5B encoder + linear head
bash run_lora_classifier.sh [seed] [gpu]   # LoRA fine-tuned Qwen2.5-Coder-1.5B-Instruct
bash run_full_classifier.sh [seed] [gpu]   # full fine-tune of Qwen2.5-Coder-1.5B
```
Paper results average seeds 42 and 123456 — run each script twice, once per seed.

**Prompting-based classifiers (API):**
```bash
bash run_claude_classifier.sh            # Claude zero-shot
bash run_fewshot_classifier_claude.sh    # Claude few-shot (default: 1 shot/class)
bash run_gpt_classifier.sh               # GPT zero-shot
bash run_fewshot_classifier_gpt.sh       # GPT few-shot
```

Each `train_*.py` script above produces its own `pca.png`/`tsne.png` automatically (`--tsne` flag). RQ3/SpecValidator analysis (evaluating the classifier on held-out CLEAN items) and the combined multi-panel figures are local `scratch/` utilities, not part of the tracked pipeline — see that directory if you need to regenerate them.

---

## Reproducibility

All scripts use fixed seeds (`--seed 42` or `--seed 123456`); classifier results in the paper are averaged over both. Pre-computed results for all classifiers and inference runs are included in the repository.

To reproduce classifier results from scratch, delete the relevant output directory and re-run the corresponding shell script.

---

## Models Used

| Category | Models |
|----------|--------|
| API (code-gen + classifier baselines) | GPT-5-mini, Claude Sonnet 4.5 (`claude-sonnet-4-5`) |
| Classifier backbone | Qwen2.5-Coder-1.5B / 1.5B-Instruct |

Note: earlier results used `claude-sonnet-4-20250514`, which Anthropic has since retired; classifier results now use `claude-sonnet-4-5`. `inference_results/claude/` (Stage 2, code-generation evaluation, unrelated to the classifiers) still reflects the original model and is unaffected by this change.

Local open-source code-gen models (CodeLlama, DeepSeek-Coder, StarCoder2, Codestral, Qwen2.5-Coder 7B–32B) belong to the separate code-generation-robustness study noted above and are not part of this repo.
