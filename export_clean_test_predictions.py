#!/usr/bin/env python3
"""
Reproduce the seed-42 train/val split from train_lora_classifier.py,
extract val samples with true label CLEAN, run classifier inference,
and save results to an Excel file.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType
import pandas as pd
from tqdm import tqdm

# ── Labels ────────────────────────────────────────────────────────────────────
LABEL2ID = {"LV": 0, "SF": 1, "US": 2, "CLEAN": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 4

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"


# ── Model (same as training) ───────────────────────────────────────────────────
class LoRAPromptClassifier(nn.Module):
    def __init__(self, encoder, hidden_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def get_embeddings(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def forward(self, input_ids, attention_mask):
        emb = self.get_embeddings(input_ids, attention_mask)
        return self.head(self.dropout(emb))


# ── Data loading (identical to training) ──────────────────────────────────────
def load_mutated(path: str, label: str) -> List[Tuple[str, int]]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not obj.get("applicable", True):
                continue
            text = obj.get("mutated_prompt", "").strip()
            if text:
                records.append((text, LABEL2ID[label]))
    return records


def load_clean(path: str, text_field: str) -> List[Tuple[str, int]]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get(text_field, "").strip()
            if text:
                records.append((text, LABEL2ID["CLEAN"]))
    return records


def load_all_data(data_dir: str) -> List[Tuple[str, int]]:
    data_dir = Path(data_dir)
    all_records: List[Tuple[str, int]] = []

    mutation_files = [
        (data_dir / "mutations/humanEval_lv_with_tests.jsonl",     "LV"),
        (data_dir / "mutations/humanEval_SF_with_tests.jsonl",     "SF"),
        (data_dir / "mutations/HumanEval_US_with_tests.jsonl",     "US"),
        (data_dir / "mutations/mbpp_LV_with_tests.jsonl",          "LV"),
        (data_dir / "mutations/mbpp_SF_with_tests.jsonl",          "SF"),
        (data_dir / "mutations/mbpp_US_with_tests.jsonl",          "US"),
        (data_dir / "mutations/livecodebench_LV_with_tests.jsonl", "LV"),
        (data_dir / "mutations/livecodebench_SF_with_tests.jsonl", "SF"),
        (data_dir / "mutations/livecodebench_US_with_tests.jsonl", "US"),
    ]
    for path, label in mutation_files:
        if path.exists():
            records = load_mutated(str(path), label)
            print(f"  {path.name}: {len(records):5d} {label}")
            all_records.extend(records)
        else:
            print(f"  {path.name}: not found, skipping")

    clean_files = [
        (data_dir / "datasets/humanEval/HumanEval.jsonl",                "prompt"),
        (data_dir / "datasets/mbpp/mbpp.jsonl",                          "text"),
        (data_dir / "datasets/livecodebench/livecodebench_public.jsonl", "prompt"),
    ]
    for path, field in clean_files:
        if path.exists():
            records = load_clean(str(path), field)
            print(f"  {path.name}: {len(records):5d} CLEAN")
            all_records.extend(records)
        else:
            print(f"  {path.name}: not found, skipping")

    return all_records


# ── Dataset ───────────────────────────────────────────────────────────────────
class PromptDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=512):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]

    def collate_fn(self, batch):
        texts, labels = zip(*batch)
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"], torch.tensor(labels, dtype=torch.long)


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    all_preds, all_probs = [], []
    for input_ids, attention_mask, _ in tqdm(loader, desc="Inferring"):
        logits = model(input_ids.to(device), attention_mask.to(device))
        probs = torch.softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    return all_preds, all_probs


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default=".",                                          help="Root dir with JSONL files")
    parser.add_argument("--ckpt",       default="./lora_classifier_outputs/seed42/best_lora_classifier.pt")
    parser.add_argument("--output",     default="./clean_test_predictions.xlsx",              help="Output Excel file")
    parser.add_argument("--model_name", default=MODEL_NAME)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--val_split",  type=float, default=0.2)
    parser.add_argument("--gpus",       default=None)
    args = parser.parse_args()

    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # Reproduce exact same shuffle + split
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("\nLoading data (reproducing seed-42 split)...")
    all_records = load_all_data(args.data_dir)
    random.shuffle(all_records)
    print(f"Total records: {len(all_records)}")

    n_val = int(len(all_records) * args.val_split)
    val_records = all_records[:n_val]
    print(f"Val set size:  {len(val_records)}")

    # Filter to CLEAN-labeled samples only
    clean_val = [(text, label) for text, label in val_records if label == LABEL2ID["CLEAN"]]
    print(f"CLEAN in val:  {len(clean_val)}")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})
    lora_cfg_dict = ckpt.get("lora_config", {}) or {}

    # Use model from checkpoint, not CLI default
    model_name = saved_args.get("model_name", args.model_name)
    print(f"Model (from checkpoint): {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base encoder...")
    base_encoder = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.float16,
        device_map="auto",
    )
    hidden_dim = base_encoder.config.hidden_size

    # Apply LoRA with the same config used during training
    lora_r     = lora_cfg_dict.get("r",            saved_args.get("lora_r",      8))
    lora_alpha = lora_cfg_dict.get("lora_alpha",   saved_args.get("lora_alpha", 16))
    lora_drop  = lora_cfg_dict.get("lora_dropout", saved_args.get("lora_dropout", 0.05))
    print(f"LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_drop}")
    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_drop,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    encoder = get_peft_model(base_encoder, lora_config)
    input_device = next(encoder.parameters()).device

    model = LoRAPromptClassifier(encoder, hidden_dim=hidden_dim, num_classes=NUM_CLASSES,
                                  dropout=saved_args.get("dropout", 0.1))
    model.dropout = model.dropout.to(input_device)
    model.head = model.head.to(input_device)

    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print("Checkpoint loaded.")

    # ── Run inference on CLEAN val samples ───────────────────────────────────
    ds = PromptDataset(clean_val, tokenizer, args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=ds.collate_fn, num_workers=2)

    preds, probs = run_inference(model, loader, input_device)

    # ── Build DataFrame ───────────────────────────────────────────────────────
    texts = [text for text, _ in clean_val]
    rows = []
    for i, (text, true_label_id) in enumerate(clean_val):
        pred_id = preds[i]
        prob_row = probs[i]
        rows.append({
            "index_in_val":   i,
            "text":           text,
            "true_label":     "CLEAN",
            "predicted_label": ID2LABEL[pred_id],
            "correct":        pred_id == true_label_id,
            "prob_LV":        round(float(prob_row[0]), 4),
            "prob_SF":        round(float(prob_row[1]), 4),
            "prob_US":        round(float(prob_row[2]), 4),
            "prob_CLEAN":     round(float(prob_row[3]), 4),
        })

    df = pd.DataFrame(rows)
    print(f"\nPrediction breakdown:")
    print(df["predicted_label"].value_counts().to_string())
    print(f"\nCorrect (predicted CLEAN): {df['correct'].sum()} / {len(df)}")

    df.to_excel(args.output, index=False)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
