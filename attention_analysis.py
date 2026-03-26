"""
Token-level attention analysis across all evaluated models on LV mutations.

For each model we compute the last-token attention row (avg over heads, last layer)
on 100 HumanEval LV and 100 LiveCodeBench LV examples, then report what fraction
of attention falls on each prompt region.

Results are saved per-model to attention_results/<model_slug>.json so a crash
does not force a full re-run.  The final plot and HTML report are regenerated
from those JSON files.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ───────────────────────────── config ──────────────────────────────────────
MODELS = [
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "codellama/CodeLlama-7b-Instruct-hf",
    "bigcode/starcoder2-15b-instruct-v0.1",
    "mistralai/Codestral-22B-v0.1",
    "deepseek-ai/deepseek-coder-33b-instruct",
    "codellama/CodeLlama-34b-Instruct-hf",
    "Qwen/Qwen2.5-Coder-32B-Instruct",
]

HE_LV_FILE   = "datasets/humanEval/HumanEval_lx_mutated.jsonl"
LCB_LV_FILE  = "datasets/livecodebench/livecodebench_LV_mutated.jsonl"
N_HE         = 163   # all HumanEval LV applicable samples
N_LCB        = 1054  # all LCB LV applicable samples
RESULTS_DIR = Path("attention_results")
OUTPUT_PLOT = "attention_analysis_all_models.png"
OUTPUT_HTML = "attention_analysis_all_models.html"
MAX_TOK_LEN_SMALL = 768   # < 20B params
MAX_TOK_LEN_LARGE = 384   # >= 20B params (eager-attn matrix alone ~3GB at 384 tok)
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

RESULTS_DIR.mkdir(exist_ok=True)

# short display names for plots
SHORT_NAMES = {
    "deepseek-ai/deepseek-coder-6.7b-instruct":  "DS-6.7B",
    "Qwen/Qwen2.5-Coder-7B-Instruct":            "Qwen-7B",
    "codellama/CodeLlama-7b-Instruct-hf":         "CL-7B",
    "bigcode/starcoder2-15b-instruct-v0.1":       "SC2-15B",
    "mistralai/Codestral-22B-v0.1":               "Codestral-22B",
    "deepseek-ai/deepseek-coder-33b-instruct":    "DS-33B",
    "codellama/CodeLlama-34b-Instruct-hf":        "CL-34B",
    "Qwen/Qwen2.5-Coder-32B-Instruct":            "Qwen-32B",
}

HE_SEGS  = ["signature", "description", "examples"]
LCB_SEGS = ["description", "io_format", "sample_io"]

SEG_COLORS = {
    "signature":   "#e74c3c",
    "description": "#3498db",
    "examples":    "#2ecc71",
    "io_format":   "#9b59b6",
    "sample_io":   "#f39c12",
}

# ───────────────────────────── data loading ─────────────────────────────────

def load_examples(path: str, n: int) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("applicable", True):
                rows.append(rec)
            if len(rows) == n:
                break
    return rows


# ───────────────────────── prompt formatting ────────────────────────────────

def build_prompt(mutated_prompt: str, model_id: str, tokenizer) -> str:
    name = model_id.lower()
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": mutated_prompt.strip()}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    if "llama" in name:
        return f"<s>[INST] {mutated_prompt.strip()} [/INST]"
    if "deepseek" in name:
        return f"### Instruction:\n{mutated_prompt.strip()}\n### Response:\n"
    if "qwen" in name:
        return f"<|im_start|>user\n{mutated_prompt.strip()}\n<|im_end|>\n<|im_start|>assistant\n"
    if any(k in name for k in ("mistral", "codestral")):
        return f"<s>[INST] {mutated_prompt.strip()} [/INST]"
    return mutated_prompt.strip()


# ───────────────────────── segment detection ────────────────────────────────

def segment_humaneval(prompt_text: str, offsets: list[tuple]) -> dict[str, list[int]]:
    body_start = _find_body_start(prompt_text)
    sig_start  = prompt_text.find("def ", body_start)
    doc_open   = prompt_text.find('"""', sig_start) if sig_start != -1 else -1
    if doc_open == -1:
        doc_open = prompt_text.find("'''", sig_start) if sig_start != -1 else -1

    first_ex = re.search(r'>>>', prompt_text[doc_open:]) if doc_open != -1 else None
    first_ex_char = (doc_open + first_ex.start()) if first_ex else len(prompt_text)

    doc_close = prompt_text.find('"""', first_ex_char)
    if doc_close == -1:
        doc_close = prompt_text.find("###", first_ex_char)
    doc_end = doc_close if doc_close != -1 else len(prompt_text)

    def _region(char: int) -> str:
        if sig_start != -1 and doc_open != -1 and sig_start <= char < doc_open:
            return "signature"
        if doc_open != -1 and doc_open <= char < first_ex_char:
            return "description"
        if first_ex_char <= char < doc_end:
            return "examples"
        return "other"

    result: dict[str, list[int]] = {k: [] for k in ("signature", "description", "examples", "other")}
    for i, (s, e) in enumerate(offsets):
        result[_region((s + e) // 2)].append(i)
    return result


def segment_lcb(prompt_text: str, offsets: list[tuple]) -> dict[str, list[int]]:
    body_start = _find_body_start(prompt_text)
    resp_start = _find_resp_start(prompt_text)
    body       = prompt_text[body_start:resp_start]

    input_m  = re.search(r'\bInput\b',    body)
    sample_m = re.search(r'Sample Input', body)
    note_m   = re.search(r'\bNote\b',     body)

    input_char  = (body_start + input_m.start())  if input_m  else resp_start
    sample_char = (body_start + sample_m.start()) if sample_m else resp_start
    note_char   = (body_start + note_m.start())   if note_m   else resp_start

    def _region(char: int) -> str:
        if char < body_start or char >= resp_start:
            return "other"
        if char < input_char:
            return "description"
        if char < sample_char:
            return "io_format"
        if char < note_char:
            return "sample_io"
        return "other"

    result: dict[str, list[int]] = {k: [] for k in ("description", "io_format", "sample_io", "other")}
    for i, (s, e) in enumerate(offsets):
        result[_region((s + e) // 2)].append(i)
    return result


def _find_body_start(text: str) -> int:
    """Return char index of the actual prompt content (last user turn)."""
    # Try markers that immediately precede the user content, most specific first.
    for marker in ("### Instruction:\n", "<|im_start|>user\n", "[INST] ", "[INST]"):
        idx = text.rfind(marker)   # rfind = last occurrence = innermost user turn
        if idx != -1:
            return idx + len(marker)
    return 0


def _find_resp_start(text: str) -> int:
    """Return char index where the assistant response begins (after user content)."""
    body = _find_body_start(text)
    # Search ONLY after body_start so we don't hit system-turn markers.
    for marker in ("### Response:", "[/INST]", "<|im_end|>", "<|im_start|>assistant"):
        idx = text.find(marker, body)
        if idx != -1:
            return idx
    return len(text)


# ───────────────────────── attention extraction ─────────────────────────────

LARGE_MODELS = {"mistralai/Codestral-22B-v0.1",
                "deepseek-ai/deepseek-coder-33b-instruct",
                "codellama/CodeLlama-34b-Instruct-hf",
                "Qwen/Qwen2.5-Coder-32B-Instruct"}


def get_attention(model, tokenizer, prompt_text: str, model_id: str
                  ) -> tuple[list[str], list[tuple], np.ndarray]:
    max_len = MAX_TOK_LEN_LARGE if model_id in LARGE_MODELS else MAX_TOK_LEN_SMALL
    enc = tokenizer(
        prompt_text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
    )
    input_ids = enc["input_ids"].to(DEVICE)
    offsets   = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]

    with torch.no_grad():
        out = model(input_ids=input_ids, output_attentions=True)

    last_layer = out.attentions[-1][0]                        # (H, S, S)
    last_tok   = last_layer[:, -1, :].mean(0).cpu().float().numpy()   # (S,)
    if np.isnan(last_tok).any():
        raise ValueError("NaN in attention weights (possible overflow — check dtype/rope)")
    tokens     = tokenizer.convert_ids_to_tokens(input_ids[0])
    return tokens, offsets, last_tok


# ──────────────────────────── per-model run ─────────────────────────────────

def run_model(model_id: str, he_examples: list[dict], lcb_examples: list[dict],
              prompt_key: str = "mutated_prompt") -> dict:
    slug      = model_id.replace("/", "_")
    suffix    = "_orig" if prompt_key == "original_prompt" else "_lv"
    cache     = RESULTS_DIR / f"{slug}{suffix}.json"
    if cache.exists():
        print(f"  [cached] {model_id} ({suffix})")
        return json.loads(cache.read_text())

    print(f"\n{'='*60}")
    print(f"Loading {model_id} …")

    # Mistral3 / Codestral compat
    try:
        from transformers.models.mistral3 import Mistral3Config, Mistral3ForConditionalGeneration
        AutoModelForCausalLM.register(Mistral3Config, Mistral3ForConditionalGeneration)
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=torch.bfloat16,   # bfloat16: same exponent range as fp32, avoids fp16 NaN overflow
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    print(f"Model loaded. Running {len(he_examples)} HE + {len(lcb_examples)} LCB examples …")

    he_stats:  dict[str, list[float]] = {s: [] for s in HE_SEGS  + ["other"]}
    lcb_stats: dict[str, list[float]] = {s: [] for s in LCB_SEGS + ["other"]}

    def process(examples, seg_fn, stats, label):
        for ex in examples:
            prompt = build_prompt(ex[prompt_key], model_id, tokenizer)
            try:
                _, offsets, attn = get_attention(model, tokenizer, prompt, model_id)
                segs  = seg_fn(prompt, offsets)
                total = attn.sum() + 1e-9
                for seg in stats:
                    stats[seg].append(float(attn[segs.get(seg, [])].sum() / total))
            except Exception as err:
                print(f"    SKIP {ex['task_id']}: {err}")
                for seg in stats:
                    stats[seg].append(float("nan"))
        print(f"  {label} done.")

    process(he_examples,  segment_humaneval, he_stats,  "HumanEval")
    process(lcb_examples, segment_lcb,       lcb_stats, "LCB")

    result = {"model_id": model_id, "prompt_key": prompt_key, "he": he_stats, "lcb": lcb_stats}
    cache.write_text(json.dumps(result))

    # free GPU memory before next model
    model.cpu()
    del model
    gc.collect()
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return result


# ──────────────────────────── plotting ──────────────────────────────────────

def norm_means(stats: dict, segs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (means, stds) normalised within content regions, in % ."""
    rows = [
        [stats[s][i] for s in segs]
        for i in range(len(stats[segs[0]]))
        if not any(np.isnan(stats[s][i]) for s in segs)
    ]
    if not rows:
        z = np.zeros(len(segs))
        return z, z
    mat = np.array(rows)                           # (N, n_segs)
    row_sum = mat.sum(axis=1, keepdims=True) + 1e-9
    mat = mat / row_sum * 100
    return mat.mean(axis=0), mat.std(axis=0)


def make_comparison_plot(all_results: list[dict]):
    n_models = len(all_results)
    names    = [SHORT_NAMES.get(r["model_id"], r["model_id"].split("/")[-1]) for r in all_results]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    fig.suptitle(
        "Attention by Region – All Models on LV Mutations\n"
        "(normalised within content tokens, last-layer last-token, avg heads)",
        fontsize=13, fontweight="bold",
    )

    def draw(ax, results, segs, title):
        x     = np.arange(n_models)
        width = 0.65
        bottoms = np.zeros(n_models)
        all_means = []
        all_stds  = []
        for seg in segs:
            seg_means = []
            seg_stds  = []
            for r in results:
                m, s = norm_means(r["data"], segs)
                seg_means.append(m[segs.index(seg)])
                seg_stds.append(s[segs.index(seg)])
            seg_means = np.array(seg_means)
            ax.bar(x, seg_means, width, bottom=bottoms,
                   color=SEG_COLORS[seg], label=seg, alpha=0.88)
            # add % labels inside bar if wide enough
            for xi, (bot, h) in enumerate(zip(bottoms, seg_means)):
                if h > 6:
                    ax.text(xi, bot + h / 2, f"{h:.0f}%",
                            ha="center", va="center", fontsize=7.5,
                            color="white", fontweight="bold")
            bottoms += seg_means
            all_means.append(seg_means)
            all_stds.append(np.array(seg_stds))

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("% of content-region attention", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # re-package results for draw()
    he_packed  = [{"data": r["he"]}  for r in all_results]
    lcb_packed = [{"data": r["lcb"]} for r in all_results]

    draw(axes[0], he_packed,  HE_SEGS,  f"HumanEval LV  (n={N_HE})")
    draw(axes[1], lcb_packed, LCB_SEGS, f"LiveCodeBench LV  (n={N_LCB})")

    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    print(f"\nPlot → {OUTPUT_PLOT}")
    plt.close(fig)


def print_summary_table(all_results: list[dict]):
    print("\n" + "="*72)
    print("SUMMARY TABLE  (normalised content attention, mean ± std %)")
    print("="*72)

    print(f"\n{'Model':<18} {'sig':>8} {'desc':>8} {'ex':>8}   "
          f"{'desc':>8} {'io_fmt':>8} {'sio':>8}")
    print(f"{'':18} {'--- HumanEval ---':>26}   {'--- LCB ---':>26}")
    print("-"*72)

    for r in all_results:
        name = SHORT_NAMES.get(r["model_id"], r["model_id"].split("/")[-1])
        hm, hs = norm_means(r["he"],  HE_SEGS)
        lm, ls = norm_means(r["lcb"], LCB_SEGS)
        print(f"{name:<18} "
              f"{hm[0]:5.1f}±{hs[0]:.0f}  {hm[1]:5.1f}±{hs[1]:.0f}  {hm[2]:5.1f}±{hs[2]:.0f}   "
              f"{lm[0]:5.1f}±{ls[0]:.0f}  {lm[1]:5.1f}±{ls[1]:.0f}  {lm[2]:5.1f}±{ls[2]:.0f}")


# ─────────────────────────────── main ───────────────────────────────────────

if __name__ == "__main__":
    he_examples  = load_examples(HE_LV_FILE,  N_HE)
    lcb_examples = load_examples(LCB_LV_FILE, N_LCB)
    print(f"Loaded {len(he_examples)} HumanEval + {len(lcb_examples)} LCB examples.")

    all_results_lv   = []
    all_results_orig = []
    for model_id in MODELS:
        all_results_lv.append(  run_model(model_id, he_examples, lcb_examples, "mutated_prompt"))
        all_results_orig.append(run_model(model_id, he_examples, lcb_examples, "original_prompt"))

    print("\n=== LV MUTATIONS ===")
    print_summary_table(all_results_lv)
    print("\n=== ORIGINAL PROMPTS ===")
    print_summary_table(all_results_orig)
    make_comparison_plot(all_results_lv)
    print(f"Done. Plot → {OUTPUT_PLOT}")
