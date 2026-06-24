"""
Data analysis script

"""
import random, warnings
import numpy as np
import torch

import config
from data import load_and_prepare, run_eda, token_length_analysis
from model import load_tokenizer

warnings.filterwarnings('ignore')

# Seed
random.seed(config.SEED)
np.random.seed(config.SEED)

print("=== DATA ANALYSIS ===\n")

# Load data
df, train_df, val_df, test_df, _, _ = load_and_prepare()

# EDA
print("\n--- Word-count stats ---")
run_eda(df)

# Token analysis
print("\n--- Token length analysis ---")
tokenizer = load_tokenizer()
token_length_analysis(df, tokenizer)

# Quick data summary
print("\n--- Split summary ---")
print(f"  Train: {len(train_df):,}")
print(f"  Val:   {len(val_df):,}")
print(f"  Test:  {len(test_df):,}")
print(f"  Total: {len(df):,}")

# Sample prompts
print("\n--- Sample prompt ---")
row = df.iloc[0]
from data import format_chat
print(format_chat(row['instruction'], row['schema'])[:400])
print(f"...\nCompletion: {row['completion'][:100]}")

print("\nDone!")
