#!/usr/bin/env python3
"""
For each prompt in clean_test_predictions.xlsx, ask Claude whether it looks
genuinely CLEAN or whether the classifier's label (LV / US) is correct.

Adds column: claude_judgment  -> "CLEAN" | "LV" | "US"
             claude_reason    -> one-sentence explanation
"""

import os
import time
import pandas as pd
import anthropic

SYSTEM = """You are an expert at identifying two types of prompt quality issues in coding problems:

- LV (Lexical Vagueness): the problem uses vague, ambiguous, or domain-specific vocabulary
  that could mislead a solver into the wrong algorithm or interpretation
  (e.g. "currency" implying a financial direction, "entities" being too abstract).

- US (Underspecification): the problem omits or under-constrains an important constraint
  that a solver needs to reason correctly (e.g. missing a value bound, an edge case condition,
  or a key relationship between variables).

- CLEAN: the problem is clearly and completely stated with no misleading vocabulary or
  missing constraints.

Respond with exactly one line in this format:
LABEL | one-sentence reason

Where LABEL is one of: CLEAN, LV, US"""

def judge(client, text):
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=120,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Classify this coding problem prompt:\n\n{text[:1500]}"}],
    )
    raw = msg.content[0].text.strip()
    if '|' in raw:
        label, reason = raw.split('|', 1)
        label  = label.strip().upper()
        reason = reason.strip()
    else:
        label  = raw.split()[0].upper()
        reason = raw
    if label not in ('CLEAN', 'LV', 'US'):
        label = 'CLEAN'
    return label, reason


def main():
    df = pd.read_excel('clean_test_predictions.xlsx')

    if 'claude_judgment' not in df.columns:
        df['claude_judgment'] = None
        df['claude_reason']   = None

    client = anthropic.Anthropic()   # uses ANTHROPIC_API_KEY from env

    todo = df[df['claude_judgment'].isna()].index.tolist()
    print(f"To evaluate: {len(todo)} rows")

    for i, idx in enumerate(todo):
        text = df.at[idx, 'text']
        try:
            label, reason = judge(client, text)
        except Exception as e:
            print(f"  row {idx}: error {e}, retrying...")
            time.sleep(5)
            try:
                label, reason = judge(client, text)
            except Exception as e2:
                print(f"  row {idx}: failed again: {e2}")
                label, reason = 'ERROR', str(e2)

        df.at[idx, 'claude_judgment'] = label
        df.at[idx, 'claude_reason']   = reason

        if (i + 1) % 50 == 0 or (i + 1) == len(todo):
            df.to_excel('clean_test_predictions.xlsx', index=False)
            print(f"  [{i+1}/{len(todo)}] saved")

        time.sleep(0.3)   # gentle rate limiting

    print("\nDone.")
    print(df['claude_judgment'].value_counts().to_string())

    # Quick agreement check with classifier
    mispred = df[df['predicted_label'] != 'CLEAN']
    agree = (mispred['claude_judgment'] == mispred['predicted_label']).sum()
    print(f"\nClassifier agrees with Claude on {agree}/{len(mispred)} misclassified samples")

if __name__ == '__main__':
    main()
