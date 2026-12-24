<div align="center">
  <img src="logo.png" alt="PLM-CUP Logo" width="100" height="100">
  
# PLM-CUP

  Exploiting Pre-trained Language Model for Cross-city Urban Flow Prediction
  Guided by Information-theoretic Analysis
</div>

---

## Environment Setup

### Option 1: Using GPT-2 as Pre-trained Model

Create conda environment from the provided configuration:

```bash
conda env create -f environment_gpt2.yml
conda activate plm-cup-gpt2
```

### Option 2: Using Qwen3-0.6B as Pre-trained Model

Create conda environment from the provided configuration:

```bash
conda env create -f environment_qwen3.yml
conda activate plm-cup-qwen3
```

## Installation

If you prefer manual installation instead of using the provided conda environments:

```bash
pip install torch transformers numpy pandas scipy tqdm
```

## Usage

After setting up the environment and preparing the pre-trained model, run the following commands:

```bash
# Basic training with GPT-2
sh run.sh --model PLM_CUP \
  --data /path/to/your/data \
  --pretrain_path /path/to/your/pretrain/directory/gpt2 \
  --pretrain_model gpt2

# Basic training with Qwen3-0.6B
sh run.sh --model PLM_CUP \
  --data /path/to/your/data \
  --pretrain_path /path/to/your/pretrain/directory/qwen3 \
  --pretrain_model qwen3-0.6b

# Transfer Learning
sh run.sh --model PLM_CUP \
  --data /path/to/your/data \
  --pretrain_path /path/to/your/pretrain/directory/[gpt2|qwen3] \
  --pretrain_model [gpt2|qwen3-0.6b] \
  --pretrained_model_path /path/to/your/best_epoch_X_component \
  --source_nodes 225 \
  --is_transfer True \
  --train_ratio 100
```

**Note**: Replace `/path/to/your/pretrain/directory` with your local model directory (or a Hugging Face model ID such as `openai-community/gpt2` or `Qwen/Qwen3-0.6B`).

## Parameters

### Required Parameters

- `--model`: Model name (e.g., `PLM_CUP`)
- `--data`: Full path to dataset directory
- `--pretrain_path`: Full path or Hugging Face ID of pre-trained model (GPT-2 or Qwen3)

### Optional Parameters

- `--save`: Full path to save logs and checkpoints
- `--pretrained_model_path`: Path prefix of saved transfer components (without `_A.pth` / `_B.pth`)
- `--source_nodes`: Source-domain node count for transfer learning (default: `--num_nodes`)
- `--load_model`: Full checkpoint `.pth` path to resume model weights
- `--batch_size`: Batch size (default: 64)
- `--epochs`: Number of epochs (default: 500)
- `--learning_rate`: Learning rate (default: 0.0005)
- `--device`: Device (default: `cuda:0`)
- `--gpt_layers`: Number of PLM layers (default: 6)
- `--use_lora`: Use LoRA (default: `True`)
- `--train_ratio`: Percentage of training data (default: 100)
- `--is_transfer`: Enable transfer learning (default: `False`)
- `--pretrain_model`: Pre-trained model name (`gpt2` or `qwen3-0.6b`, default: `gpt2`)
- `--lora_r`: LoRA rank (default: 16)
- `--lora_alpha`: LoRA alpha (default: 64)
- `--seed`: Random seed (default: 42)
- `--fix_mode`: `engineering` (default, stability fixes with original architecture/schedule) or `full` (enables multi-head cross-node attention, branch pruning, standard warmup, BF16/AMP, and post-PLM alignment)

## Dataset Format

- 15×15 grid
- 1-hour intervals
- 6 hours input → 1 hour output
