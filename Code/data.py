"""
Data loading, cleaning, EDA, prompt building, and splitting.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from datasets import Dataset

import config


# ── Prompt helpers ──

def format_chat(instruction, schema):
    """Build a ChatML prompt (for inference)."""
    user_msg = instruction
    if schema and schema.strip():
        user_msg = f"{instruction}\n\nSchema:\n{schema}"
    return (
        f"<|im_start|>system\n{config.SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build_prompt(instruction, schema):
    """Same as format_chat — used during dataset creation."""
    return format_chat(instruction, schema)


# ── SQL helpers ──

def sql_complexity(sql):
    """Classify SQL by structural complexity."""
    sql_up = sql.upper()
    joins   = sql_up.count('JOIN')
    nesting = sql_up.count('SELECT') - 1
    has_agg = bool(re.search(r'\b(COUNT|SUM|AVG|MAX|MIN)\b', sql_up))
    has_grp = 'GROUP BY' in sql_up

    score = joins * 2 + nesting * 3 + has_agg + has_grp
    if score == 0:   return 'Simple'
    elif score <= 3: return 'Medium'
    elif score <= 6: return 'Complex'
    else:            return 'Very Complex'


def is_valid_sql(sql):
    """Check if string looks like real SQL."""
    s = sql.upper()
    has_keyword = bool(re.search(r'\b(SELECT|INSERT|UPDATE|DELETE|CREATE|WITH)\b', s))
    return has_keyword and len(s.split()) >= config.MIN_SQL_TOKENS


# ── Main data pipeline ──

def load_and_prepare():
    """Load CSV, clean, deduplicate, subsample, split, return everything."""

    # Load
    print(f"Loading dataset from: {config.DATASET_PATH}")
    raw_df = pd.read_csv(config.DATASET_PATH)
    print(f"  Rows: {len(raw_df):,}  Columns: {list(raw_df.columns)}")

    # Extract columns
    df = raw_df[['instruction', 'input', 'response']].copy()
    df.columns = ['instruction', 'schema', 'sql']
    if 'source' in raw_df.columns:
        df['source'] = raw_df['source']
    else:
        df['source'] = 'unknown'

    df['instruction'] = df['instruction'].fillna('').astype(str).str.strip()
    df['schema']      = df['schema'].fillna('').astype(str).str.strip()
    df['sql']         = df['sql'].fillna('').astype(str).str.strip()
    # Clean up "nan" strings from astype conversion
    df['schema'] = df['schema'].replace('nan', '')
    df = df[df['sql'].str.len() > 0].reset_index(drop=True)
    print(f"  Valid rows: {len(df):,}")

    # Complexity labels
    df['complexity'] = df['sql'].apply(sql_complexity)

    # Deduplicate
    before = len(df)
    df.drop_duplicates(subset=['instruction', 'sql'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  Dedup: {before:,} -> {len(df):,}")

    # Filter invalid SQL
    before = len(df)
    df = df[df['sql'].apply(is_valid_sql)].reset_index(drop=True)
    print(f"  SQL filter: {before:,} -> {len(df):,}")

    # Clean SQL whitespace
    df['sql'] = df['sql'].apply(lambda s: re.sub(r'\s+', ' ', s.strip()).rstrip(';'))

    # Remove length outliers (P99)
    df['total_words'] = (df['instruction'].str.split().str.len() +
                         df['schema'].str.split().str.len() +
                         df['sql'].str.split().str.len())
    P99 = df['total_words'].quantile(0.99)
    before = len(df)
    df = df[df['total_words'] <= P99].reset_index(drop=True)
    print(f"  Length filter (P99={P99:.0f}): {before:,} -> {len(df):,}")

    # Subsample (stratified by complexity)
    target_n = config.SAMPLE_SIZE
    if len(df) > target_n:
        comp_counts = df['complexity'].value_counts()
        min_needed = max(2, int(len(df) * (1 - target_n / len(df))) + 1)
        strat_col = df['complexity'].copy()
        for grp in comp_counts[comp_counts < min_needed].index:
            strat_col[strat_col == grp] = 'Other'
        df, _ = train_test_split(df, train_size=target_n / len(df),
                                  stratify=strat_col, random_state=config.SEED)
        df = df.reset_index(drop=True)
        print(f"  Subsampled to {len(df):,}")

    # Build prompt + completion columns
    df['prompt']     = df.apply(lambda r: build_prompt(r['instruction'], r['schema']), axis=1)
    df['completion'] = df['sql'].apply(lambda s: f"{s}<|im_end|>")

    # Train / Val / Test split
    train_df, temp_df = train_test_split(
        df, test_size=(1 - config.TRAIN_RATIO),
        stratify=df['complexity'], random_state=config.SEED
    )
    val_ratio_adj = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_ratio_adj),
        stratify=temp_df['complexity'], random_state=config.SEED
    )
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # HuggingFace datasets
    train_dataset = Dataset.from_pandas(train_df[['prompt', 'completion']].reset_index(drop=True))
    val_dataset   = Dataset.from_pandas(val_df[['prompt', 'completion']].reset_index(drop=True))

    return df, train_df, val_df, test_df, train_dataset, val_dataset


# ── EDA plots ──

def run_eda(df):
    """Print stats and show simple histograms."""
    df['instr_len']  = df['instruction'].str.split().str.len()
    df['schema_len'] = df['schema'].str.split().str.len()
    df['sql_len']    = df['sql'].str.split().str.len()

    for col in ['instr_len', 'schema_len', 'sql_len']:
        print(f"  {col}: mean={df[col].mean():.1f}, median={df[col].median():.0f}, max={df[col].max()}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(df['instr_len'], bins=50)
    axes[0].set_title('Instruction Length')
    axes[1].hist(df['schema_len'], bins=50)
    axes[1].set_title('Schema Length')
    axes[2].hist(df['sql_len'], bins=50)
    axes[2].set_title('SQL Length')
    plt.tight_layout()
    plt.show()

    print(f"\nComplexity:\n{df['complexity'].value_counts()}")
    print(f"\nSources:\n{df['source'].value_counts().head(10)}")


def token_length_analysis(df, tokenizer):
    """Analyze token lengths and show histogram."""
    sample_idx = df.sample(min(3000, len(df)), random_state=config.SEED).index
    sample_full = (df.loc[sample_idx, 'prompt'] + df.loc[sample_idx, 'completion']).tolist()

    batch_encoded = tokenizer(sample_full, truncation=False, return_length=True)
    token_lengths = np.array(batch_encoded['length'])

    print(f"Token length stats (n={len(sample_full)}):")
    for label, val in [("Mean", token_lengths.mean()), ("Median", np.median(token_lengths)),
                        ("P95", np.percentile(token_lengths, 95)), ("Max", token_lengths.max())]:
        print(f"  {label:8s}: {val:.0f}")

    coverage = (token_lengths <= config.MAX_SEQ_LEN).mean() * 100
    print(f"\nMAX_SEQ_LEN={config.MAX_SEQ_LEN} covers {coverage:.1f}% of samples")

    plt.figure(figsize=(10, 4))
    plt.hist(token_lengths, bins=60)
    plt.axvline(config.MAX_SEQ_LEN, color='red', linestyle='--', label=f"Cutoff={config.MAX_SEQ_LEN}")
    plt.xlabel('Token count')
    plt.ylabel('Count')
    plt.title('Token Length Distribution')
    plt.legend()
    plt.tight_layout()
    plt.show()
