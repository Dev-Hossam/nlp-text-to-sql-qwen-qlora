"""
Test script — evaluate a saved model (adapters or merged) on the test set,
and run interactive queries.

Usage:
    python test.py                          # test with adapters
    python test.py --merged                 # test with merged model
    python test.py --query "Find all users" # single query
"""
import argparse, os, random, warnings
import numpy as np
import torch

import config
from data import load_and_prepare, format_chat
from model import (
    load_tokenizer, evaluate_model, generate_sql,
    normalize_sql,
)

warnings.filterwarnings('ignore')

# Seed
random.seed(config.SEED)
np.random.seed(config.SEED)
torch.manual_seed(config.SEED)


def load_trained_model(use_merged=False):
    """Load either LoRA adapters on top of the base model, or the merged model."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    if use_merged:
        # ── Merged (standalone) model ──
        path = os.path.join(config.OUTPUT_DIR, 'merged_model')
        path = os.path.abspath(path)
        print(f"Loading merged model from: {path}")
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map='auto',
        )
    else:
        # ── Base model + LoRA adapters ──
        adapter_path = os.path.join(config.OUTPUT_DIR, 'lora_adapters')
        adapter_path = os.path.abspath(adapter_path)
        print(f"Loading base model + adapters from: {adapter_path}")

        # Verify the adapter folder has the expected files before loading
        required = ['adapter_config.json', 'adapter_model.safetensors']
        missing = [f for f in required if not os.path.exists(os.path.join(adapter_path, f))]
        if missing:
            # Some versions save as model.safetensors — accept that too
            alt_missing = [f for f in missing if f != 'adapter_model.safetensors']
            if alt_missing or not os.path.exists(os.path.join(adapter_path, 'model.safetensors')):
                raise FileNotFoundError(
                    f"Adapter folder looks incomplete. Missing: {missing}\n"
                    f"Expected in: {adapter_path}\n"
                    f"Run train.py first to generate the adapter files."
                )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        # Load the base model in 4-bit
        base_model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID,
            quantization_config=bnb_config,
            trust_remote_code=True,
            device_map='auto',
            attn_implementation='flash_attention_2',
        )

        # Load adapter weights on top — this is the correct, standard way.
        # PeftModel.from_pretrained reads adapter_config.json automatically
        # and loads only the small adapter weights, not the full base model.
        #
        # The old approach (LoraConfig(**dict) + get_peft_model + manual
        # safetensors load) broke because adapter_config.json contains extra
        # PEFT-specific keys (peft_type, base_model_name_or_path, …) that
        # LoraConfig.__init__ doesn't accept, causing a TypeError.
        model = PeftModel.from_pretrained(base_model, adapter_path)

    model.eval()
    print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    return model


def run_test_suite(model, tokenizer, test_df):
    """Run full evaluation on test set."""
    print(f"\nEvaluating on {config.EVAL_SAMPLES} test samples...")
    metrics = evaluate_model(model, tokenizer, test_df,
                              n_samples=config.EVAL_SAMPLES, label='Test')

    print(f"\n=== TEST RESULTS ===")
    print(f"  Exact Match: {metrics['exact_match']:.3f} ({metrics['exact_match']*100:.1f}%)")
    print(f"  Token F1:    {metrics['token_f1']:.3f}")
    print(f"  BLEU:        {metrics['bleu']:.3f}")
    print(f"  EM by complexity: {metrics['em_by_complexity']}")

    # Show examples
    raw = metrics['raw']
    print("\n=== SUCCESSES ===")
    for _, row in raw[raw['exact_match']].head(3).iterrows():
        print(f"  Q: {row['instruction'][:80]}")
        print(f"  Gold: {row['gold_sql'][:90]}")
        print(f"  Pred: {row['pred_sql'][:90]}\n")

    print("=== FAILURES ===")
    for _, row in raw[~raw['exact_match']].head(3).iterrows():
        print(f"  Q: {row['instruction'][:80]}")
        print(f"  Gold: {row['gold_sql'][:90]}")
        print(f"  Pred: {row['pred_sql'][:90]}")
        print(f"  F1:   {row['token_f1']:.3f}\n")

    return metrics


def run_interactive(model, tokenizer):
    """Test with custom queries."""
    test_cases = [
        {
            'instruction': 'Find all customers who placed more than 5 orders in 2023',
            'schema': (
                'CREATE TABLE customers (id INT PRIMARY KEY, name TEXT, email TEXT);\n'
                'CREATE TABLE orders (id INT, customer_id INT, order_date DATE, total REAL);'
            ),
        },
        {
            'instruction': 'What is the average salary by department, sorted highest first?',
            'schema': 'CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);',
        },
        {
            'instruction': 'Find products that have never been ordered',
            'schema': (
                'CREATE TABLE products (id INT, name TEXT, price REAL);\n'
                'CREATE TABLE order_items (order_id INT, product_id INT, quantity INT);'
            ),
        },
    ]

    print("\n=== INTERACTIVE SQL GENERATION ===")
    for i, tc in enumerate(test_cases, 1):
        sql = generate_sql(model, tokenizer, tc['instruction'], tc['schema'])
        print(f"\n[{i}] Q: {tc['instruction']}")
        print(f"    Schema: {tc['schema'][:80]}...")
        print(f"    SQL: {sql}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test fine-tuned Text-to-SQL model')
    parser.add_argument('--merged', action='store_true',
                        help='Use merged model instead of adapters')
    parser.add_argument('--query', type=str,
                        help='Run a single query')
    parser.add_argument('--schema', type=str, default='',
                        help='Schema for --query')
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    print(f"GPU: {torch.cuda.get_device_name()}")

    tokenizer = load_tokenizer()
    model = load_trained_model(use_merged=args.merged)

    if args.query:
        # Single query mode
        sql = generate_sql(model, tokenizer, args.query, args.schema)
        print(f"\nQ: {args.query}")
        print(f"SQL: {sql}")
    else:
        # Full test suite
        _, _, _, test_df, _, _ = load_and_prepare()
        run_test_suite(model, tokenizer, test_df)
        run_interactive(model, tokenizer)

    print("\nDone!")