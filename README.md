# NLP Text-to-SQL Fine-Tuning

This project fine-tunes a Qwen2.5 language model for natural-language-to-SQL generation using supervised fine-tuning and LoRA/QLoRA-style adapters.

## Overview

The pipeline loads a text-to-SQL dataset, formats each example as an instruction/schema prompt, evaluates the base model, fine-tunes with LoRA adapters, evaluates the tuned model, and saves both adapter and merged-model artifacts for later testing.

## Project Structure

```text
Code/
  analyze.py          Exploratory data analysis and token length checks
  config.py           Dataset, model, LoRA, and training configuration
  data.py             Dataset loading, cleaning, formatting, and splitting
  model.py            Tokenizer/model loading, LoRA setup, inference, metrics, saving
  train.py            End-to-end fine-tuning workflow
  test.py             Evaluation and interactive SQL generation
  requirements.txt    Python dependencies

Test_Results/
  Test_Results_1.5B.txt
  Test_Results_1.5B-Instruct.txt
  Test_Results_7B-Coder-Instruct.txt
```

## Model and Training

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Task: text-to-SQL generation
- Fine-tuning approach: LoRA/QLoRA
- Metrics: exact match, token F1, BLEU, and complexity-level breakdowns
- Runtime requirement: CUDA GPU

## Usage

Install dependencies:

```bash
pip install -r Code/requirements.txt
```

Update the dataset and output paths in `Code/config.py`, then run:

```bash
cd Code
python analyze.py
python train.py
python test.py
```

For a single interactive query:

```bash
python test.py --query "Find all customers who placed more than 5 orders in 2023" --schema "CREATE TABLE customers (id INT, name TEXT);"
```

## Notes

Large datasets, checkpoints, LoRA adapters, merged models, and generated training outputs are intentionally excluded from this repository.
