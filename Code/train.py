"""
Training script — run this to fine-tune the model.

Usage:
    python train.py
"""
import os, random, warnings
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import TrainerCallback
from trl import SFTTrainer, SFTConfig

import config
from data import load_and_prepare, run_eda, token_length_analysis
from model import (
    load_tokenizer, load_base_model, load_quantized_model,
    get_lora_config, evaluate_model, save_adapters, merge_and_save, free_gpu,
)

warnings.filterwarnings('ignore')


# ── Seed everything ──
random.seed(config.SEED)
np.random.seed(config.SEED)
torch.manual_seed(config.SEED)
torch.cuda.manual_seed_all(config.SEED)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)


# ── GPU check ──
assert torch.cuda.is_available(), "CUDA GPU required!"
print(f"GPU:  {torch.cuda.get_device_name()}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ── Step 1: Load and prepare data ──
print("\n=== DATA ===")
tokenizer = load_tokenizer()
df, train_df, val_df, test_df, train_dataset, val_dataset = load_and_prepare()
run_eda(df)
token_length_analysis(df, tokenizer)


# ── Step 2: Baseline evaluation ──
print("\n=== BASELINE EVALUATION ===")
base_model = load_base_model()
baseline_metrics = evaluate_model(base_model, tokenizer, test_df,
                                   n_samples=config.EVAL_SAMPLES, label='Baseline')
print(f"  Exact Match: {baseline_metrics['exact_match']:.3f} ({baseline_metrics['exact_match']*100:.1f}%)")
print(f"  Token F1:    {baseline_metrics['token_f1']:.3f}")
print(f"  BLEU:        {baseline_metrics['bleu']:.3f}")
del base_model
free_gpu()


# ── Step 3: Load quantized model + LoRA ──
print("\n=== MODEL LOADING ===")
model = load_quantized_model()
peft_config = get_lora_config()
print(f"LoRA: rank={config.LORA_R}, alpha={config.LORA_ALPHA}")


# ── Step 4: Training callback ──
class MetricsLogger(TrainerCallback):
    def __init__(self):
        self.train_losses, self.eval_losses = [], []
        self.steps, self.eval_steps = [], []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            self.train_losses.append(logs['loss'])
            self.steps.append(state.global_step)
        if logs and 'eval_loss' in logs:
            self.eval_losses.append(logs['eval_loss'])
            self.eval_steps.append(state.global_step)

metrics_logger = MetricsLogger()


# ── Step 5: Training config ──
training_args = SFTConfig(
    output_dir=config.OUTPUT_DIR,
    max_length=config.MAX_SEQ_LEN,
    num_train_epochs=config.EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE,
    per_device_eval_batch_size=config.BATCH_SIZE,
    gradient_accumulation_steps=config.GRAD_ACCUM,
    learning_rate=config.LEARNING_RATE,
    lr_scheduler_type=config.LR_SCHEDULER,
    warmup_ratio=config.WARMUP_RATIO,
    weight_decay=config.WEIGHT_DECAY,
    optim='adamw_torch_fused',
    bf16=True,
    fp16=False,
    neftune_noise_alpha=5,
    completion_only_loss=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False},
    dataloader_pin_memory=True,
    dataloader_num_workers=config.NUM_WORKERS,
    dataloader_prefetch_factor=config.PREFETCH,
    logging_steps=25,
    eval_strategy='steps',
    eval_steps=config.EVAL_STEPS,
    save_strategy='steps',
    save_steps=config.SAVE_STEPS,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    greater_is_better=False,
    seed=config.SEED,
    report_to='none',
)

print(f"Effective batch: {config.BATCH_SIZE * config.GRAD_ACCUM}")
print(f"Workers: {config.NUM_WORKERS} (prefetch {config.PREFETCH}x)")


# ── Step 6: Train ──
print("\n=== TRAINING ===")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
    callbacks=[metrics_logger],
)

print(f"Fine-tuning {config.MODEL_ID} with LoRA rank={config.LORA_R}...")
print(f"  {len(train_dataset):,} samples, {config.EPOCHS} epochs")
train_result = trainer.train()
print(f"Done! Time: {train_result.metrics['train_runtime']/60:.1f} min")
print(f"Final loss: {train_result.metrics.get('train_loss', 'N/A')}")
torch.cuda.empty_cache()


# ── Step 7: Training curves ──
if metrics_logger.steps:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(metrics_logger.steps, metrics_logger.train_losses)
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Loss')
    axes[1].plot(metrics_logger.eval_steps, metrics_logger.eval_losses, marker='o')
    axes[1].set_title('Validation Loss')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Loss')
    plt.tight_layout()
    curves_path = os.path.join(config.OUTPUT_DIR, 'training_curves.png')
    plt.savefig(curves_path, dpi=150)
    plt.close()
    print(f"Training curves saved to {curves_path}")


# ── Step 8: Post-training evaluation ──
# IMPORTANT: use trainer.model (the PeftModel), NOT the raw `model` variable.
# SFTTrainer wraps the base model into a new PeftModel object stored as
# trainer.model; the original `model` variable still points to the raw base.
print("\n=== POST-TRAINING EVALUATION ===")
trainer.model.eval()
finetuned_metrics = evaluate_model(trainer.model, tokenizer, test_df,
                                    n_samples=config.EVAL_SAMPLES, label='Fine-tuned')
print(f"  Exact Match: {finetuned_metrics['exact_match']:.3f} ({finetuned_metrics['exact_match']*100:.1f}%)")
print(f"  Token F1:    {finetuned_metrics['token_f1']:.3f}")
print(f"  BLEU:        {finetuned_metrics['bleu']:.3f}")

improvement = (finetuned_metrics['exact_match'] - baseline_metrics['exact_match']) * 100
print(f"  Improvement: +{improvement:.1f}pp Exact Match")


# ── Step 9: Comparison plots ──
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, name in zip(axes, ['exact_match', 'token_f1', 'bleu']):
    ax.bar(['Baseline', 'Fine-tuned'],
           [baseline_metrics[name], finetuned_metrics[name]])
    ax.set_title(name.replace('_', ' ').title())
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(config.OUTPUT_DIR, 'comparison.png'), dpi=150)
plt.close()

levels = ['Simple', 'Medium', 'Complex', 'Very Complex']
x = np.arange(len(levels))
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - 0.2,
       [baseline_metrics['em_by_complexity'].get(c, 0) for c in levels],
       0.35, label='Baseline')
ax.bar(x + 0.2,
       [finetuned_metrics['em_by_complexity'].get(c, 0) for c in levels],
       0.35, label='Fine-tuned')
ax.set_xticks(x)
ax.set_xticklabels(levels)
ax.set_ylabel('Exact Match')
ax.set_title('Performance by SQL Complexity')
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(config.OUTPUT_DIR, 'complexity.png'), dpi=150)
plt.close()
print(f"Plots saved to {config.OUTPUT_DIR}/")


# ── Step 10: Save adapters, then merge ──
# Pass trainer.model (PeftModel) so save_adapters writes only the small adapter
# weights, not the full base-model weights.
print("\n=== SAVING ===")
adapter_path = save_adapters(trainer.model, tokenizer, config.OUTPUT_DIR)

del model, trainer
free_gpu()

merged_path = merge_and_save(adapter_path, tokenizer, config.OUTPUT_DIR)


# ── Summary ──
print("\n" + "=" * 50)
print("EXPERIMENT SUMMARY")
print("=" * 50)
print(f"Model:      {config.MODEL_ID}")
print(f"Method:     QLoRA (4-bit NF4)")
print(f"LoRA:       rank={config.LORA_R}, alpha={config.LORA_ALPHA}")
print(f"Data:       {len(train_df):,} train / {len(test_df):,} test")
print(f"Epochs:     {config.EPOCHS}")
print(f"Batch:      {config.BATCH_SIZE}x{config.GRAD_ACCUM} = {config.BATCH_SIZE*config.GRAD_ACCUM}")
print("-" * 50)
print(f"BASELINE:    EM={baseline_metrics['exact_match']*100:.1f}%  "
      f"F1={baseline_metrics['token_f1']:.3f}  BLEU={baseline_metrics['bleu']:.3f}")
print(f"FINE-TUNED:  EM={finetuned_metrics['exact_match']*100:.1f}%  "
      f"F1={finetuned_metrics['token_f1']:.3f}  BLEU={finetuned_metrics['bleu']:.3f}")
print(f"Improvement: +{improvement:.1f}pp Exact Match")
print("=" * 50)
print(f"\nAdapters:     {adapter_path}")
print(f"Merged model: {merged_path}")
print("Done!")