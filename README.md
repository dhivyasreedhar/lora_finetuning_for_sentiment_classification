# lora_finetuning_for_sentiment_classification

# LoRA Fine-tuning for Sentiment Classification

## Project Summary

Fine-tuned GPT-2 Medium on the Rotten Tomatoes dataset using Low-Rank Adaptation (LoRA), achieving **88% test accuracy** while updating only **~5.5% of parameters**. Ablated rank r and scaling factor α across multiple PEFT configurations, outperforming full fine-tuning baseline with faster convergence and stronger generalization.

## Overview

This project implements **Low-Rank Adaptation (LoRA)**, a parameter-efficient fine-tuning method, applied to GPT-2 for sentiment classification on the Rotten Tomatoes dataset. The implementation achieves **~88% test accuracy** while updating only **~5.5% of model parameters**, demonstrating significant improvements in training efficiency and parameter optimization compared to full fine-tuning.

## Key Features

- **LoRA Implementation**: Custom implementation of low-rank decomposition matrices injected into transformer attention layers
- **Parameter Efficiency**: Reduces trainable parameters by ~95% compared to full fine-tuning
- **Fast Convergence**: Faster training with better generalization performance
- **Configurable Architecture**: Support for various LoRA ranks (r), scaling factors (α), and dropout rates
- **Comprehensive Evaluation**: Integrated W&B logging and accuracy metrics on held-out test set
- **Multiple Model Sizes**: Support for GPT-2 variants (small, medium, large, XL)

## Project Structure

```
handout/
├── lora.py              # LoRA layer implementation
├── model.py             # GPT model with LoRA integration
├── dataloader.py        # Rotten Tomatoes dataset loader
├── train.py             # Training script with distributed support
├── generate.py          # Inference and evaluation script
├── requirements.txt     # Python dependencies
├── test_lora.py         # Unit tests for LoRA implementation
├── run_in_colab.ipynb   # Google Colab notebook
├── run_in_collab.ipynb  # Google Colab notebook (alternative)
├── wandb_api.json       # W&B credentials (user-provided)
└── data.pt              # Cached test data
```

## File Descriptions

| File | Purpose |
|------|---------|
| **lora.py** | Core LoRA layer implementation with trainable low-rank matrices |
| **model.py** | GPT transformer model enhanced with LoRA support |
| **dataloader.py** | Data loading and prompt template for sentiment classification |
| **train.py** | Training loop with checkpointing, logging, and optional DDP support |
| **generate.py** | Model inference and accuracy evaluation on test set |
| **test_lora.py** | Unit tests validating LoRA functionality |
| **requirements.txt** | Required Python packages |

## Installation

```bash
pip install -r handout/requirements.txt
```

### Requirements
- torch
- transformers
- datasets
- tiktoken
- wandb
- tqdm

## Usage

### 1. Setup W&B API Key

Create or update `handout/wandb_api.json`:
```json
{
    "wandb_api_key": "your_wandb_api_key_here"
}
```

### 2. Training with LoRA

#### Default Configuration (r=128, α=512)
```bash
cd handout
python train.py \
    --out_dir="gpt-lora-default" \
    --init_from="gpt2-medium"
```

#### Custom LoRA Parameters
```bash
python train.py \
    --out_dir="gpt-lora-r16" \
    --init_from="gpt2-medium" \
    --lora_rank=16 \
    --lora_alpha=64 \
    --lora_dropout=0.05 \
    --learning_rate=2.5e-4 \
    --max_iters=600000
```

#### Full Fine-tuning (No LoRA)
```bash
python train.py \
    --out_dir="gpt-full-finetune" \
    --init_from="gpt2-medium" \
    --lora_rank=0 \
    --dropout=0.05
```

### 3. Inference & Evaluation

#### Generate with Pretrained Model
```bash
python generate.py --init_from="gpt2-medium"
```

#### Evaluate Fine-tuned Model
```bash
python generate.py --out_dir="gpt-lora-default"
```

#### Evaluate Last Iteration Checkpoint
```bash
python generate.py --out_dir="gpt-lora-default" --ckpt_last
```

### 4. Run Unit Tests

```bash
python -m pytest test_lora.py -v
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lora_rank` | 128 | Rank of low-rank decomposition matrices |
| `lora_alpha` | 512 | Scaling factor for LoRA updates |
| `lora_dropout` | 0.05 | Dropout rate for LoRA layers |
| `learning_rate` | 2.5e-4 | Training learning rate |
| `max_iters` | 600000 | Maximum training iterations |
| `batch_size` | 12 | Training batch size |
| `eval_interval` | 5 | Validation evaluation interval |
| `init_from` | - | Model initialization (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`) |
| `out_dir` | - | Output directory for checkpoints |

## LoRA Architecture

For each linear layer in the transformer, LoRA adds:
```
Output = W₀x + (α/r) * BA x
```

Where:
- **W₀**: Pretrained weight matrix (frozen)
- **B**: Low-rank matrix (d_out × r)
- **A**: Low-rank matrix (r × d_in)
- **α**: Scaling factor
- **r**: Rank of decomposition

## Results

### Experimental Comparisons

| Configuration | Parameters Fine-tuned | Test Accuracy |
|---------------|----------------------|---------------|
| No Fine-tuning (GPT2-Medium) | 0% | ~72% |
| Full Fine-tuning (dropout=0.05) | 100% | ~86% |
| LoRA (r=16, α=64) | ~0.4% | ~85% |
| LoRA (r=128, α=512) | **~5.5%** | **~88%** |
| LoRA (r=196, α=784) | ~8.2% | **~88%** |

## Training Features

- **Checkpointing**: Automatic saving of best validation checkpoint
- **W&B Integration**: Real-time training metrics and validation loss curves
- **Distributed Training**: Optional DDP support for multi-GPU training
- **Learning Rate Decay**: Optional warmup and cosine annealing schedule
- **Gradient Clipping**: Prevent gradient explosion during training

## Inference & Evaluation

The `generate.py` script:
1. Loads test dataset from Rotten Tomatoes (1,066 examples)
2. Constructs prompts for each example using sentiment prompt template
3. Generates model predictions with configurable sampling (temperature, top_k)
4. Converts text outputs to binary labels (1=positive, 0=negative, -1=uncertain)
5. Computes accuracy against ground truth labels
6. Reports metrics for both best validation checkpoint and last iteration checkpoint

### Output Files

- `results.json`: Summary statistics (accuracy, positive/negative counts)
- `predictions.json`: Detailed predictions with model responses and true labels

## Dataset

**Rotten Tomatoes Dataset** (from HuggingFace):
- **Train**: 8,530 examples
- **Validation**: 1,066 examples
- **Test**: 1,066 examples
- **Classes**: Binary (positive/negative sentiment)
- Auto-downloads on first run

## Google Colab

For GPU-accelerated training on Colab:
1. Open `run_in_colab.ipynb` or `run_in_collab.ipynb`
2. Update `wandb_api.json` with your API key
3. Execute cells sequentially
4. Expected runtime: 25-30 minutes for full training on Colab T4 GPU

## Testing & Validation

Run the test suite to validate LoRA implementation:

```bash
python test_lora.py
```

Tests cover:
- LoRA layer initialization
- Parameter freezing/unfreezing
- Forward pass correctness
- Training and evaluation modes
- Weight reset functionality

## Development Notes

### Model Support
- ✅ GPT-2 (small, medium, large, XL)
- Can be extended to other transformer architectures (BERT, LLaMA, etc.)

### Hardware
- GPU recommended (CUDA/Apple Silicon)
- CPU mode available (slower training)
- Distributed training supported (DDP backend: NCCL/Gloo)

### Prompt Template

The `dataloader.py` module provides the sentiment classification prompt template. You can modify `get_sentiment_prompt()` to experiment with different prompt formulations.

### Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| CUDA out of memory | Reduce `batch_size`, use smaller model (`gpt2` vs `gpt2-large`) |
| Poor label predictions | Increase `max_new_tokens`, adjust temperature, check prompt template |
| Slow convergence | Increase `learning_rate`, adjust `lora_alpha` |
| W&B connection error | Verify `wandb_api.json` key, run `wandb login` |
| Labels not being extracted | Ensure model generates "positive" or "negative" in output |

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [GPT-2 Paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [Rotten Tomatoes Dataset](https://huggingface.co/datasets/rotten_tomatoes)

