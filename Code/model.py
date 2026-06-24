"""
Model loading, tokenizer setup, LoRA config, and inference helpers.
"""
import re
import gc
import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

import config
from data import format_chat


# ── Tokenizer ──

def load_tokenizer():
    """Load tokenizer with left-padding for batched generation."""
    print(f"Loading tokenizer: {config.MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = 'left'
    print(f"  Vocab: {len(tokenizer):,}  Padding: {tokenizer.padding_side}")
    return tokenizer


# ── Model loading ──

def load_base_model():
    """Load base model in BF16 (for baseline eval)."""
    print(f"Loading base model: {config.MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map='auto',
    )
    model.eval()
    print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    return model


def load_quantized_model():
    """Load model in 4-bit QLoRA mode with flash attention."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading {config.MODEL_ID} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map='auto',
        attn_implementation='flash_attention_2',
    )
    # Required when using gradient checkpointing with quantized models
    model.config.use_cache = False
    print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    print(f"  GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model


def get_lora_config():
    """Return LoRA config for SFTTrainer."""
    return LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj'],
        bias='none',
        task_type='CAUSAL_LM',
    )


# ── Inference ──

def generate_sql(model, tokenizer, instruction, schema, max_new_tokens=200):
    """Generate SQL for a single question."""
    prompt = format_chat(instruction, schema)
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True,
                       max_length=config.MAX_SEQ_LEN).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.1, do_sample=True, top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:],
                                 skip_special_tokens=True)
    return generated.split('<|im_end|>')[0].strip()


def generate_sql_batch(model, tokenizer, instructions, schemas,
                       max_new_tokens=200, batch_size=8):
    """Batched generation — runs multiple prompts through the GPU at once."""
    prompts = [format_chat(inst, sch) for inst, sch in zip(instructions, schemas)]
    all_preds = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        inputs = tokenizer(
            batch, return_tensors='pt', truncation=True,
            max_length=config.MAX_SEQ_LEN, padding=True,
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.1, do_sample=True, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        # inputs are LEFT-padded, so all sequences share the same padded length;
        # every output beyond prompt_len is generated text.
        prompt_len = inputs['input_ids'].shape[1]
        for seq in out:
            generated = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            all_preds.append(generated.split('<|im_end|>')[0].strip())

    return all_preds


# ── Evaluation metrics ──

def normalize_sql(sql):
    return re.sub(r'\s+', ' ', sql.strip().rstrip(';')).upper()


def token_f1(pred, gold):
    p_tok = set(normalize_sql(pred).split())
    g_tok = set(normalize_sql(gold).split())
    if not p_tok or not g_tok:
        return 0.0
    common = p_tok & g_tok
    if not common:
        return 0.0
    prec = len(common) / len(p_tok)
    rec  = len(common) / len(g_tok)
    return 2 * prec * rec / (prec + rec)


def evaluate_model(model, tokenizer, eval_df, n_samples=100, label=''):
    """Evaluate model on test samples (batched)."""
    sample = eval_df.sample(
        min(n_samples, len(eval_df)),
        random_state=config.SEED,
    ).reset_index(drop=True)

    preds = generate_sql_batch(
        model, tokenizer,
        sample['instruction'].tolist(),
        sample['schema'].tolist(),
        batch_size=8,
    )

    results = []
    for pred, (_, row) in zip(preds, sample.iterrows()):
        gold = row['sql']
        em = normalize_sql(pred) == normalize_sql(gold)
        f1 = token_f1(pred, gold)
        try:
            bleu = sentence_bleu(
                [normalize_sql(gold).split()],
                normalize_sql(pred).split(),
                smoothing_function=SmoothingFunction().method1,
            )
        except Exception:
            bleu = 0.0
        results.append({
            'instruction': row['instruction'],
            'gold_sql':    gold,
            'pred_sql':    pred,
            'exact_match': em,
            'token_f1':    f1,
            'bleu':        bleu,
            'complexity':  row.get('complexity', 'Unknown'),
        })

    rdf = pd.DataFrame(results)
    return {
        'exact_match':       rdf['exact_match'].mean(),
        'token_f1':          rdf['token_f1'].mean(),
        'bleu':              rdf['bleu'].mean(),
        'em_by_complexity':  rdf.groupby('complexity')['exact_match'].mean().to_dict(),
        'raw':               rdf,
    }


# ── Save & Merge ──

def save_adapters(model, tokenizer, output_dir):
    """Save LoRA adapter weights only.

    IMPORTANT: `model` here must be the PeftModel (i.e. trainer.model),
    NOT the raw base model.  Calling .save_pretrained() on a PeftModel
    writes only the small adapter weights + adapter_config.json — exactly
    what is needed to reload with PeftModel.from_pretrained() later.

    The old pattern `model.model.save_pretrained(...)` was wrong: it
    unwrapped to the base model and saved full weights, which broke both
    the adapter folder size and test.py's loader.
    """
    adapter_path = os.path.join(output_dir, 'lora_adapters')
    os.makedirs(adapter_path, exist_ok=True)

    # Save adapter weights + config (NOT the full base model)
    model.save_pretrained(adapter_path)
    # Save tokenizer alongside so test.py can load from one folder
    tokenizer.save_pretrained(adapter_path)
    print(f"Adapters saved to: {adapter_path}")
    return adapter_path


def merge_and_save(adapter_path, tokenizer, output_dir):
    """Merge LoRA weights into the base model and save a standalone copy."""
    merged_path = os.path.join(output_dir, 'merged_model')
    os.makedirs(merged_path, exist_ok=True)

    print("Merging LoRA into base model...")
    base = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map='auto',
    )
    # PeftModel.from_pretrained loads adapter weights on top of the base model
    merged = PeftModel.from_pretrained(base, adapter_path)
    merged = merged.merge_and_unload()   # folds adapters into base weights

    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    print(f"Merged model saved to: {merged_path}")

    del base, merged
    gc.collect()
    torch.cuda.empty_cache()
    return merged_path


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU memory freed.")