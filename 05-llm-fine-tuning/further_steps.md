# Further Steps & What You Can Do

This guide covers everything you can do with this pipeline, what to do next, and how to use it for your IBM AI/ML Engineer portfolio.

---

## What You Need Before Starting

| Item | How to Get It | Cost |
|------|--------------|------|
| **HuggingFace Token** | https://huggingface.co/settings/tokens | Free |
| **OpenAI API Key** | https://platform.openai.com/api-keys | Pay-as-you-go (~$5 to start) |
| **GPU Access** (for training) | Google Colab, Lambda Labs, RunPod, or local GPU | Free (Colab) / $0.50-2/hr |
| **W&B Account** (optional) | https://wandb.ai/signup | Free tier |

---

## Phase 1: Get It Running (Day 1)

### 1.1 Install and Verify

```bash
cd 05-llm-fine-tuning
pip install -e ".[judge,dev]"
pytest tests/ -v   # Should see 113 passed
```

### 1.2 Set Your Keys

```bash
export HF_TOKEN=hf_...
export OPENAI_API_KEY=sk-...
```

### 1.3 Check Memory Estimate (No GPU Needed)

```bash
llm-finetune info --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

This tells you how much VRAM the training run will need. TinyLlama + QLoRA needs ~6GB.

### 1.4 Run Your First Training

**Option A: Local GPU (NVIDIA 8GB+)**
```bash
llm-finetune train --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

**Option B: Google Colab (Free GPU)**
```python
# In a Colab notebook:
!git clone <your-repo-url>
%cd 05-llm-fine-tuning
!pip install -e ".[judge]"

import os
os.environ["HF_TOKEN"] = "hf_..."
os.environ["OPENAI_API_KEY"] = "sk-..."

!llm-finetune train --config src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml
```

**Option C: Apple Silicon Mac (M1/M2/M3)**
- Works with MPS backend
- Change `attn_implementation` to `"sdpa"` in the YAML config
- QLoRA with TinyLlama works on 16GB RAM Macs

---

## Phase 2: Generate Synthetic Data with ChatGPT (Day 2)

Instead of using existing datasets, generate your own domain-specific training data.

### 2.1 Self-Instruct: Generate from Seeds

```python
from src.data.synthetic_generator import (
    LLMClient, SelfInstructGenerator, GenerationConfig,
    SeedExample, save_generated_dataset
)

client = LLMClient(model_name="gpt-4o")
config = GenerationConfig(model_name="gpt-4o", num_samples=200, temperature=0.8)

# Write 5-10 high-quality seed examples in YOUR domain
seeds = [
    SeedExample(
        instruction="What is the difference between supervised and unsupervised learning?",
        output="Supervised learning uses labeled data where each input has a known output..."
    ),
    SeedExample(
        instruction="Explain gradient descent with an analogy.",
        output="Imagine you're on a foggy mountain and need to reach the valley..."
    ),
    # Add more seeds relevant to your target domain
]

dataset = generator.generate(seed_examples=seeds, num_instructions=200)
save_generated_dataset(dataset, "data/my_synthetic_data.jsonl")
print(f"Generated {len(dataset)} examples. Cost: ~$1-3 for 200 samples with GPT-4o")
```

### 2.2 Evol-Instruct: Make Instructions Harder

```python
from src.data.synthetic_generator import EvolInstructGenerator

generator = EvolInstructGenerator(config=config, client=client)

# Start with simple instructions
simple_instructions = [
    "Explain what a neural network is",
    "What is transfer learning?",
    "How do you handle missing data?",
]

# GPT-4o evolves each through 3 complexity levels
dataset = generator.generate(
    seed_instructions=simple_instructions,
    num_evolutions=3,           # 3 rounds of increasing difficulty
    evolutions_per_instruction=2 # 2 variants per instruction
)
save_generated_dataset(dataset, "data/evolved_data.jsonl")
```

### 2.3 Train on Your Synthetic Data

```yaml
# In your config YAML:
data:
  dataset_path: "./data/my_synthetic_data.jsonl"
  format: "alpaca"
```

---

## Phase 3: Evaluate with GPT-4o Judge (Day 3)

### 3.1 Single Scoring

```python
from src.evaluation.llm_judge import LLMJudge

judge = LLMJudge(judge_model="gpt-4o")

# Test your fine-tuned model
result = judge.score_single(
    instruction="Explain batch normalization in neural networks",
    response=your_model_output
)
print(f"Score: {result.score}/10")
print(f"Why: {result.explanation}")
```

### 3.2 A/B Test: Base vs Fine-Tuned

```python
# Compare base model vs your fine-tuned model
comparison = judge.compare_pairwise(
    instruction="How would you design a recommendation system?",
    response_a=base_model_response,
    response_b=finetuned_model_response,
    swap_order=True  # Eliminates position bias
)
print(f"Winner: {comparison.winner}")
print(f"Scores: Base={comparison.score_a}, Fine-tuned={comparison.score_b}")
```

### 3.3 Multi-Aspect Evaluation

```python
# Grade across specific dimensions
result = judge.score_multi_aspect(
    instruction="Design a data pipeline for real-time fraud detection",
    response=model_output,
    aspects={
        "technical_depth": "Shows understanding of streaming systems, ML models",
        "architecture": "Proper system design with scalability considerations",
        "practicality": "Solution is implementable with real tools",
        "clarity": "Well-structured and easy to follow",
    }
)
for aspect, score in result.aspects.items():
    print(f"  {aspect}: {score}/10")
```

### 3.4 Batch Evaluation

```python
# Evaluate many responses at once
results = judge.batch_evaluate(
    instructions=test_instructions,  # List of 50+ test prompts
    responses=model_responses,
    mode="multi_aspect"
)
avg = sum(r.score for r in results) / len(results)
print(f"Average score across {len(results)} examples: {avg:.1f}/10")
```

---

## Phase 4: Try Different Models & Strategies (Day 4-5)

### 4.1 Models to Try (Ordered by Size)

| Model | Size | HuggingFace ID | Notes |
|-------|------|----------------|-------|
| TinyLlama | 1.1B | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Great for learning, fast |
| Phi-3 Mini | 3.8B | `microsoft/Phi-3-mini-4k-instruct` | Strong for its size |
| Mistral | 7B | `mistralai/Mistral-7B-Instruct-v0.3` | Excellent general model |
| Llama 3.1 | 8B | `meta-llama/Llama-3.1-8B-Instruct` | Meta's latest, needs HF approval |
| Gemma 2 | 9B | `google/gemma-2-9b-it` | Google's open model |
| Qwen 2.5 | 7B | `Qwen/Qwen2.5-7B-Instruct` | Strong multilingual |

### 4.2 Datasets to Try

| Dataset | HuggingFace ID | Format | Good For |
|---------|----------------|--------|----------|
| Alpaca | `tatsu-lab/alpaca` | alpaca | General instruction following |
| OpenOrca | `Open-Orca/OpenOrca` | chatml | Reasoning and explanation |
| Code Alpaca | `sahil2801/CodeAlpaca-20k` | alpaca | Code generation |
| Medical QA | `medalpaca/medical_meadow_medical_flashcards` | alpaca | Domain-specific (medical) |
| Finance | `FinGPT/fingpt-sentiment-train` | raw | Domain-specific (finance) |
| ShareGPT | `anon8231489123/ShareGPT_Vicuna_unfiltered` | chatml | Multi-turn conversation |

### 4.3 Try DPO Alignment Training

DPO (Direct Preference Optimization) teaches the model which responses are better:

```yaml
training:
  strategy: "dpo"

data:
  dataset_name: "Anthropic/hh-rlhf"
  format: "dpo"

dpo:
  beta: 0.1
  loss_type: "sigmoid"
```

---

## Phase 5: Production Workflows (Day 6-7)

### 5.1 Hyperparameter Optimization with Optuna

```bash
pip install -e ".[hpo]"
```

```python
from src.training.hyperparameter_search import create_hpo_study

# Optuna automatically finds the best learning rate, LoRA rank, etc.
study = create_hpo_study(
    config_path="src/config/training_configs/qlora_tinyllama_gpt4_judge.yaml",
    n_trials=20,
    metric="eval_loss",
)
print(f"Best params: {study.best_params}")
print(f"Best eval_loss: {study.best_value}")
```

### 5.2 Distributed Training (Multi-GPU)

```bash
# 2 GPUs with PyTorch FSDP
torchrun --nproc_per_node=2 -m src.cli.main train --config config.yaml

# With DeepSpeed ZeRO-3
accelerate launch --config_file ds_config.yaml -m src.cli.main train --config config.yaml
```

### 5.3 Export for Deployment

```bash
# Merge LoRA adapter into base model
llm-finetune export --config config.yaml

# The merged model can be:
# - Uploaded to HuggingFace Hub
# - Converted to GGUF for llama.cpp / Ollama
# - Served with vLLM or TGI
# - Containerized with the Dockerfile.inference
```

### 5.4 Model Comparison Server

```bash
# Launch a side-by-side comparison UI
llm-finetune compare \
  --model-a TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --model-b ./outputs/qlora-tinyllama-gpt4/merged \
  --model-a-name "Base TinyLlama" \
  --model-b-name "Fine-tuned TinyLlama"
```

### 5.5 Monitoring Dashboard

```bash
# TensorBoard (training curves)
tensorboard --logdir ./outputs/qlora-tinyllama-gpt4/runs

# Streamlit dashboard (comprehensive view)
llm-finetune dashboard --output-dir ./outputs/qlora-tinyllama-gpt4

# Weights & Biases (cloud monitoring)
export WANDB_API_KEY=your_key
# Add to config: report_to: [wandb, tensorboard]
```

---

## Everything You Can Do With This Pipeline

### Data Pipeline
- [x] Load datasets from HuggingFace Hub (thousands of datasets)
- [x] Load local files: JSONL, CSV, Parquet
- [x] Generate synthetic training data with GPT-4o (Self-Instruct)
- [x] Evolve instructions to higher complexity (Evol-Instruct)
- [x] Generate instructions from responses (Backtranslation)
- [x] Format data: Alpaca, ChatML, Llama, DPO templates
- [x] Train/val/test splitting with stratification
- [x] Data augmentation (paraphrase, backtranslate, noise)
- [x] Dataset analysis (length distribution, quality stats)
- [x] Deduplication

### Training
- [x] LoRA fine-tuning (rank-16, rank-64, etc.)
- [x] QLoRA 4-bit fine-tuning (consumer GPU friendly)
- [x] Full parameter fine-tuning with FSDP
- [x] DPO preference alignment (teach model what's "better")
- [x] IPO (Identity Preference Optimization)
- [x] KTO (Kahneman-Tversky Optimization)
- [x] NEFTune noise regularization
- [x] Gradient checkpointing (save VRAM)
- [x] Mixed precision (bf16, fp16)
- [x] Cosine/linear/constant learning rate schedules
- [x] Early stopping callback
- [x] Hyperparameter search with Optuna
- [x] Multi-GPU with FSDP or DeepSpeed ZeRO-2/3

### Evaluation
- [x] Perplexity (how well the model predicts text)
- [x] BLEU score (translation/generation quality)
- [x] ROUGE score (summarization quality)
- [x] BERTScore (semantic similarity)
- [x] LLM-as-Judge with GPT-4o (structured 1-10 scoring)
- [x] Pairwise comparison (A/B testing two models)
- [x] Multi-aspect scoring (accuracy, clarity, safety, etc.)
- [x] Batch evaluation with aggregated metrics
- [x] Benchmark runners: MMLU, HellaSwag, TruthfulQA
- [x] Safety evaluation (toxicity, harmful content, refusals)
- [x] A/B model comparison framework

### Models & Export
- [x] Load any HuggingFace model with auto quantization
- [x] Merge LoRA adapters into base model
- [x] Swap/stack multiple LoRA adapters
- [x] Export to SafeTensors
- [x] Export to GGUF (for llama.cpp / Ollama)
- [x] Push to HuggingFace Hub
- [x] Auto-generate model cards

### Infrastructure
- [x] Docker containers (training + inference)
- [x] docker-compose with monitoring stack
- [x] Streamlit training dashboard
- [x] TensorBoard integration
- [x] Weights & Biases integration
- [x] CLI with Typer (all operations)
- [x] Pydantic config with env var + YAML support

---

## Portfolio Presentation Ideas

When presenting this project for the IBM AI/ML Engineer role:

### Demo 1: "I fine-tuned TinyLlama for domain X"
1. Show the YAML config
2. Show training curves (TensorBoard screenshot)
3. Show GPT-4o Judge evaluation scores (before vs after)
4. Show the model card auto-generated

### Demo 2: "I generated synthetic training data"
1. Show seed examples you wrote
2. Show GPT-4o generated 500 examples from 5 seeds
3. Show data quality analysis
4. Show how training on synthetic data improved scores

### Demo 3: "I built a full evaluation pipeline"
1. Show LLM-as-Judge scoring across aspects
2. Show A/B comparison: base vs fine-tuned
3. Show benchmark results (MMLU, HellaSwag)
4. Show safety evaluation results

### Demo 4: "I did multi-GPU distributed training"
1. Show FSDP/DeepSpeed config
2. Show memory estimation output
3. Show training speed comparison (1 vs 2 vs 4 GPUs)
4. Show the scaling efficiency

### Key Talking Points for IBM Interview
- "Built a production pipeline that supports LoRA, QLoRA, DPO, and full fine-tuning"
- "Integrated GPT-4o as LLM-as-Judge for automated quality evaluation"
- "Implemented Self-Instruct and Evol-Instruct for synthetic data generation"
- "Supports multi-GPU training with FSDP and DeepSpeed ZeRO"
- "113 unit tests, all passing, with CI/CD-ready test suite"
- "Config-driven architecture with Pydantic validation and YAML support"

---

## Common Issues & Fixes

### "CUDA out of memory"
- Reduce `per_device_train_batch_size` (try 1 or 2)
- Increase `gradient_accumulation_steps` to compensate
- Enable `gradient_checkpointing: true`
- Use `quantization: "int4"` (QLoRA)
- Reduce `max_seq_length` (try 512 or 1024)

### "Model requires authentication"
```bash
# Accept the model license on HuggingFace, then:
export HF_TOKEN=hf_your_token
huggingface-cli login --token $HF_TOKEN
```

### "OpenAI rate limit"
- Use `gpt-4o-mini` instead of `gpt-4o` for development
- Reduce batch evaluation size
- Add retry logic (already built into LLMJudge with `max_retries=3`)

### "No GPU available"
- Use Google Colab (free T4 GPU)
- Use Lambda Labs / RunPod ($0.50-2/hr)
- For just evaluation and data generation, no GPU needed (runs on CPU)

---

## Next Steps After This Project

Once you're comfortable with this pipeline, move on to:

1. **Project 01 (LLM Data Pipeline)** - Learn how to collect and clean training data at scale
2. **Project 02 (RAG Product Assistant)** - Build a retrieval-augmented generation system
3. **Project 03 (Model Optimization & Serving)** - Deploy and serve your fine-tuned model
4. **Project 04 (MLOps Platform)** - Track experiments and manage model versions
5. **Project 06 (Responsible AI Toolkit)** - Test your model for bias, toxicity, and safety

Together, these 6 projects demonstrate the full AI/ML lifecycle that IBM expects.
