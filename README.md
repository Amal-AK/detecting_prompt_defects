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

Export the following environment variables before running API-based scripts:

```bash
export OPENAI_API_KEY="sk-..."       # for GPT-5-mini inference and mutation generation
export ANTHROPIC_API_KEY="sk-ant-..." # for Claude inference and classification
```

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
├── inference_results/         # Model evaluation outputs (JSON + summary CSVs)
├── figures/                   # Generated plots and visualizations
│
├── qwen_linear_classifier_outputs/   # Frozen-encoder + linear head results
├── qwen_lora_classifier_outputs/     # LoRA classifier results
├── qwen_full_classifier_outputs/     # Full fine-tune classifier results
├── claude_zeroShot_classifier_output/
├── claude_fewshot_classifier_output/
├── gpt_classifier_output/
├── gpt_fewshot_classifier_output/
│
└── logs/                      # Execution logs
```

---

## Pipeline

The pipeline has four stages. Run them in order.

### Stage 1 — Generate Mutations

Mutate benchmark prompts using GPT-5-mini via the OpenAI Batch API.

```bash
python generate_mutants.py
```

Pre-generated mutations are already included in `datasets/` and `mutations/`. Skip this step to use the existing data.

### Stage 2 — Run Inference (Evaluate Models on Mutations)

**Local open-source models (7B–34B):**
```bash
bash run_inference.sh          # small models (7B): CodeLlama, DeepSeek, Qwen
```

**API models:**
```bash
bash run_openai_inference.sh   # GPT-5-mini
bash run_claude_inference.sh   # Claude Sonnet 4
```

Results are written to `inference_results/` and `logs/`.

**Judge mutations** (validate that mutated prompts remain semantically valid):
```bash
python mutation_judge.py --inputFile <mutated.jsonl> --outputDir judge_output/
```

### Stage 3 — Train / Run Classifiers

Train a classifier to detect mutation type from the prompt text alone.

**Embedding-based classifiers (local, GPU required):**
```bash
bash run_classifier.sh          # frozen Qwen2.5-Coder-1.5B encoder + linear head
bash run_lora_classifier.sh     # LoRA fine-tuned Qwen2.5-Coder-1.5B-Instruct
bash run_full_classifier.sh     # full fine-tune of Qwen2.5-Coder-1.5B
```

**Prompting-based classifiers (API):**
```bash
bash run_claude_classifier.sh            # Claude zero-shot
bash run_fewshot_classifier_claude.sh    # Claude few-shot (default: 1 shot/class)
bash run_gpt_classifier.sh               # GPT zero-shot
bash run_fewshot_classifier_gpt.sh       # GPT few-shot
```

All classifiers use the same fixed train/test split (80/20, seeded) for fair comparison.

### Stage 4 — Analysis

**Attention analysis** (token-level attention on LV mutations across all 8 models):
```bash
python attention_analysis.py
```

Output saved to `attention_results/` and `figures/rq2_attention_orig.png`.

---

## Reproducibility

All scripts use fixed seeds (`--seed 42` or `--seed 123456`). Pre-computed results for all classifiers and inference runs are included in the repository.

To reproduce classifier results from scratch, delete the relevant output directory and re-run the corresponding shell script.

---

## Models Used

| Category | Models |
|----------|--------|
| Small (7B) | CodeLlama-7b-Instruct, DeepSeek-Coder-6.7b-Instruct, Qwen2.5-Coder-7B-Instruct |
| Large (15B–34B) | StarCoder2-15B-Instruct, Codestral-22B, DeepSeek-Coder-33B-Instruct, CodeLlama-34b-Instruct, Qwen2.5-Coder-32B-Instruct |
| API | GPT-5-mini, Claude Sonnet 4 |
| Classifier backbone | Qwen2.5-Coder-1.5B / 1.5B-Instruct |
