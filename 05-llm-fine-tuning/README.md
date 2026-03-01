# LLM Fine-Tuning Pipeline

Production-grade pipeline for fine-tuning open-source LLMs with LoRA, QLoRA, DPO, and full fine-tuning. Uses ChatGPT (GPT-4o) as LLM-as-Judge for evaluation and synthetic training data generation.

## What This Does

1. **Loads** a pre-trained model from HuggingFace (TinyLlama, Llama, Mistral, Phi, etc.)
2. **Prepares** training data from HuggingFace Hub or local files (JSONL, CSV, Parquet)
3. **Fine-tunes** using parameter-efficient methods (LoRA/QLoRA) or full fine-tuning
4. **Evaluates** with automated metrics + GPT-4o as LLM-as-Judge
5. **Exports** the fine-tuned model (merged weights, GGUF, SafeTensors, HuggingFace Hub)

## Quick Start

### 1. Install

```bash
cd 05-llm-fine-tuning

# Core install
pip install -e .

# With ChatGPT/OpenAI support (for LLM-as-Judge and synthetic data)
pip install -e ".[judge]"

# With everything
pip install -e ".[all]"
```

### 2. Set API Keys

```bash
# Required: HuggingFace token (for gated models like Llama)
export HF_TOKEN=hf_your_token_here

# Required: OpenAI API key (for GPT-4o Judge + synthetic data generation)
export OPENAI_API_KEY=sk-your_key_here
```

### 3. Run Fine-Tuning (Quickstart with TinyLlama)

```bash
llm-finetune train --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

This will:
- Download TinyLlama-1.1B (small, fast, works on consumer hardware)
- Apply 4-bit QLoRA quantization (fits in ~6GB VRAM)
- Train on 5,000 Alpaca examples for 3 epochs
- Evaluate with GPT-4o as judge
- Save checkpoints to `./outputs/qlora-tinyllama-gpt4/`

---

## Architecture

```
src/
├── cli/                    # Command-line interface (Typer)
│   ├── main.py             # Entry point: llm-finetune
│   └── commands/           # Subcommands: prepare, train, evaluate, export
├── config/
│   ├── settings.py         # Pydantic config (env vars + YAML + CLI overrides)
│   └── training_configs/   # Pre-made YAML configs for common setups
├── data/
│   ├── dataset_loader.py   # Load from HuggingFace Hub or local files
│   ├── formatter.py        # Format to Alpaca, ChatML, Llama, DPO templates
│   ├── synthetic_generator.py  # Generate training data with GPT-4o
│   ├── augmenter.py        # Data augmentation strategies
│   ├── splitter.py         # Train/val/test splitting
│   └── analyzer.py         # Dataset statistics and quality analysis
├── training/
│   ├── trainer.py          # HuggingFace Trainer wrapper
│   ├── lora_config.py      # LoRA/QLoRA configuration
│   ├── dpo_trainer.py      # DPO/IPO/KTO alignment training
│   ├── full_finetune.py    # Full parameter fine-tuning with FSDP
│   ├── distributed.py      # Multi-GPU / DeepSpeed setup
│   ├── callbacks.py        # Early stopping, logging callbacks
│   └── hyperparameter_search.py  # Optuna HPO integration
├── evaluation/
│   ├── evaluator.py        # Perplexity, BLEU, ROUGE, BERTScore
│   ├── llm_judge.py        # GPT-4o as Judge (single, pairwise, multi-aspect)
│   ├── benchmark_runner.py # MMLU, HellaSwag, TruthfulQA
│   ├── safety_eval.py      # Toxicity and refusal detection
│   └── ab_comparison.py    # A/B model comparison
├── models/
│   ├── model_loader.py     # Load models with quantization
│   ├── adapter_manager.py  # Merge/swap LoRA adapters
│   ├── export.py           # Export to GGUF, SafeTensors, Hub
│   └── model_card.py       # Auto-generate model cards
├── inference/
│   ├── generator.py        # Text generation with sampling
│   ├── batch_inference.py  # Batch processing
│   └── comparison_server.py # Side-by-side comparison API
└── dashboard/
    └── app.py              # Streamlit training dashboard
```

---

## Usage Guide

### CLI Commands

```bash
# See all commands
llm-finetune --help

# Prepare data
llm-finetune prepare --config config.yaml

# Train
llm-finetune train --config config.yaml

# Evaluate
llm-finetune evaluate --config config.yaml

# Export model
llm-finetune export --config config.yaml

# View training info / memory estimate (no GPU needed)
llm-finetune info --config config.yaml

# Launch monitoring dashboard
llm-finetune dashboard --output-dir ./outputs

# Compare two models side-by-side
llm-finetune compare --model-a ./outputs/model-a --model-b ./outputs/model-b
```

### Training Strategies

| Strategy | VRAM Needed | Speed | Quality | When to Use |
|----------|------------|-------|---------|-------------|
| **QLoRA** | ~6GB | Fast | Good | Default choice, consumer GPUs |
| **LoRA** | ~16GB | Fast | Better | When you have more VRAM |
| **Full** | ~60GB+ | Slow | Best | Multi-GPU, maximum quality |
| **DPO** | ~16GB | Medium | Best for alignment | RLHF / preference tuning |

### Pre-Made Configs

| Config | Model | Strategy | VRAM | Dataset |
|--------|-------|----------|------|---------|
| `qlora_tinyllama_gpt4_judge.yaml` | TinyLlama-1.1B | QLoRA | ~6GB | Alpaca (5K samples) |
| `lora_llama2_7b.yaml` | Llama-2-7B | LoRA | ~16GB | Alpaca (full) |
| `qlora_mistral_7b.yaml` | Mistral-7B | QLoRA | ~8GB | OpenOrca (100K) |
| `dpo_alignment.yaml` | Llama-2-7B | DPO | ~16GB | Anthropic HH |
| `full_finetune_phi2.yaml` | Phi-2 | Full | ~24GB | Alpaca |

---

## Using GPT-4o as LLM-as-Judge

ChatGPT evaluates your fine-tuned model's outputs with structured scoring.

### Setup

```bash
pip install -e ".[judge]"
export OPENAI_API_KEY=sk-your_key_here
```

### In Config (YAML)

```yaml
eval:
  llm_judge_model: "gpt-4o"  # or gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo
```

### In Code (Python)

```python
from src.evaluation.llm_judge import LLMJudge

# Uses OpenAI by default
judge = LLMJudge(judge_model="gpt-4o")

# Score a single response (1-10)
result = judge.score_single(
    instruction="Explain quantum computing in simple terms",
    response="Quantum computing uses qubits that can be 0 and 1 simultaneously..."
)
print(f"Score: {result.score}/10 - {result.explanation}")

# Compare two models head-to-head (base vs fine-tuned)
pairwise = judge.compare_pairwise(
    instruction="Write a Python function to reverse a linked list",
    response_a=base_model_output,
    response_b=finetuned_model_output,
    swap_order=True,  # Runs both orderings to reduce position bias
)
print(f"Winner: {pairwise.winner} (A={pairwise.score_a}, B={pairwise.score_b})")

# Multi-aspect evaluation
multi = judge.score_multi_aspect(
    instruction="Explain the theory of relativity",
    response=model_output,
    aspects={
        "accuracy": "Scientific correctness",
        "clarity": "Easy to understand for a non-physicist",
        "completeness": "Covers both special and general relativity",
    }
)
print(f"Overall: {multi.score}/10")
for aspect, score in multi.aspects.items():
    print(f"  {aspect}: {score}/10")
```

### Budget-Friendly Options

| Model | Cost (per 1K evals) | Quality | Best For |
|-------|---------------------|---------|----------|
| `gpt-4o` | ~$5-10 | Best | Final evaluation |
| `gpt-4o-mini` | ~$0.30 | Good | Development iteration |
| `gpt-3.5-turbo` | ~$0.10 | OK | Quick sanity checks |

---

## Generating Synthetic Training Data with ChatGPT

Use GPT-4o to generate high-quality instruction-following datasets.

### Self-Instruct (Generate from Seed Examples)

```python
from src.data.synthetic_generator import (
    LLMClient, SelfInstructGenerator, GenerationConfig, SeedExample, save_generated_dataset
)

# OpenAI client (default)
client = LLMClient(model_name="gpt-4o")

config = GenerationConfig(
    model_name="gpt-4o",
    num_samples=100,
    temperature=0.8,
    batch_size=5,
)

generator = SelfInstructGenerator(config=config, client=client)

seeds = [
    SeedExample(
        instruction="Explain the concept of recursion in programming.",
        output="Recursion is a technique where a function calls itself to solve a problem..."
    ),
    SeedExample(
        instruction="What are the benefits of test-driven development?",
        output="TDD offers several benefits: 1) Better code design..."
    ),
]

dataset = generator.generate(seed_examples=seeds, num_instructions=100)
save_generated_dataset(dataset, "data/synthetic_train.jsonl", format="jsonl")
print(f"Generated {len(dataset)} training examples")
```

### Evol-Instruct (Evolve Complexity)

```python
from src.data.synthetic_generator import EvolInstructGenerator, GenerationConfig, LLMClient

client = LLMClient(model_name="gpt-4o")
config = GenerationConfig(model_name="gpt-4o", temperature=0.7)

generator = EvolInstructGenerator(config=config, client=client)

seed_instructions = [
    "Write a Python function to sort a list",
    "Explain how HTTP works",
    "What is the difference between SQL and NoSQL?",
]

# Each instruction gets evolved 3 times (adding constraints, deepening, etc.)
dataset = generator.generate(
    seed_instructions=seed_instructions,
    num_evolutions=3,
    evolutions_per_instruction=2,
)
print(f"Generated {len(dataset)} evolved examples")
```

---

## Step-by-Step Tutorial: Fine-Tune TinyLlama with GPT-4o Judge

### Step 1: Install and Configure

```bash
pip install -e ".[judge]"

export HF_TOKEN=hf_your_token
export OPENAI_API_KEY=sk-your_key
```

### Step 2: Check Memory Requirements (No GPU Needed)

```bash
llm-finetune info --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

This shows estimated VRAM usage, effective batch size, and training recommendations.

### Step 3: Prepare Data

```bash
llm-finetune prepare --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

Downloads the Alpaca dataset, formats it, splits into train/val/test.

### Step 4: Train

```bash
llm-finetune train --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

Training progress is logged to TensorBoard. In another terminal:

```bash
tensorboard --logdir ./outputs/qlora-tinyllama-gpt4/runs
```

### Step 5: Evaluate with GPT-4o Judge

```bash
llm-finetune evaluate --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

GPT-4o scores the model's responses on accuracy, helpfulness, clarity, creativity, and safety.

### Step 6: Export

```bash
# Merge LoRA weights into base model
llm-finetune export --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

### Step 7: Monitor with Dashboard

```bash
llm-finetune dashboard --output-dir ./outputs/qlora-tinyllama-gpt4
```

Opens a Streamlit dashboard showing training curves, evaluation results, and model comparison.

---

## Configuration

Settings are loaded with this priority: **CLI overrides > Environment variables > YAML config > Defaults**

### Environment Variables

All settings can be set via env vars with `FINETUNE_` prefix:

```bash
export FINETUNE_MODEL__NAME_OR_PATH=TinyLlama/TinyLlama-1.1B-Chat-v1.0
export FINETUNE_TRAINING__STRATEGY=qlora
export FINETUNE_TRAINING__LEARNING_RATE=0.0002
export FINETUNE_DATA__DATASET_NAME=tatsu-lab/alpaca
```

### Custom YAML Config

```yaml
model:
  name_or_path: "your-model"
  quantization: "int4"

lora:
  r: 16
  lora_alpha: 32

training:
  strategy: "qlora"
  num_train_epochs: 3
  learning_rate: 2.0e-4
  per_device_train_batch_size: 4

data:
  dataset_path: "./data/my_dataset.jsonl"  # Local file
  format: "alpaca"

eval:
  llm_judge_model: "gpt-4o"
```

---

## Hardware Requirements

| Setup | Model Size | Strategy | Min VRAM | Recommended |
|-------|-----------|----------|----------|-------------|
| Apple M1/M2/M3 | 1-3B | QLoRA | 8GB RAM | 16GB RAM |
| Single GPU | 1-3B | QLoRA | 6GB | 8GB |
| Single GPU | 7B | QLoRA | 8GB | 16GB |
| Single GPU | 7B | LoRA | 16GB | 24GB |
| Multi-GPU | 7B | Full | 2x24GB | 4x24GB |
| Multi-GPU | 13B+ | Full | 4x40GB | 8x80GB |

For the quickstart with TinyLlama + QLoRA, a laptop with 16GB RAM or a single GPU with 8GB VRAM is sufficient.

---

## Docker

```bash
# Build
docker build -t llm-finetune .

# Run with GPU
docker run --gpus all -v $(pwd)/outputs:/app/outputs \
  -e HF_TOKEN=$HF_TOKEN \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  llm-finetune train --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml

# Full stack with monitoring
docker compose up
```

---

## Tests

```bash
# Run all tests (113 passing)
pytest tests/ -v

# Run specific test modules
pytest tests/test_training.py -v
pytest tests/test_evaluation.py -v
pytest tests/test_data.py -v
```

---

## Project Summary

- **113 tests, all passing**
- **Training**: LoRA, QLoRA, DPO, IPO, KTO, Full Fine-Tune
- **LLM Providers**: GPT-4o/ChatGPT (OpenAI), Claude (Anthropic), any OpenAI-compatible API
- **Data Sources**: HuggingFace Hub, JSONL, CSV, Parquet, synthetic generation
- **Evaluation**: Perplexity, BLEU, ROUGE, BERTScore, LLM-as-Judge, Safety
- **Export**: Merged weights, GGUF, SafeTensors, HuggingFace Hub
- **Monitoring**: TensorBoard, W&B, Streamlit dashboard
- **Distributed**: FSDP, DeepSpeed ZeRO-2/3, multi-node

See [further_steps.md](./further_steps.md) for what to do next and everything you can do with this pipeline.
