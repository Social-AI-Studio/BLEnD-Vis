# BLEnD-Vis: Benchmarking Multimodal Cultural Understanding in Vision-Language Models

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2510.11178-blue)](https://arxiv.org/abs/2510.11178)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-Incomple%2FBLEnD--Vis-yellow)](https://huggingface.co/datasets/Incomple/BLEnD-Vis)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

This repository provides the dataset and code for reproducing the **BLEnD-Vis** benchmark, which evaluates Vision-Language Models (VLMs) on culturally grounded knowledge under linguistic rephrasings and visual modalities.

## 📖 Overview

BLEnD-Vis extends the [BLEnD](https://github.com/nayeon212/BLEnD) benchmark by introducing:

1. **Rephrased Questions**: Questions are reformulated so that the cultural concept becomes the subject, testing if models can identify the region/country associated with the concept.
2. **Visual Question Answering (VQA)**: Questions are paired with generated images of culturally-specific items, testing if visual context aids or hinders model performance.

### Key Findings

- Most VLMs show significant performance degradation when cultural knowledge is required alongside visual understanding
- Strong text-only performance does not guarantee robust visual reasoning about cultural concepts
- Cross-modal transfer learning shows limited improvement in bridging the text-vision gap

## 📁 Repository Structure

```
BLEnD-Vis/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── config.py                       # Configuration and constants
├── prompts.py                      # Prompt templates and region mapping
├── utils.py                        # Utility functions
│
├── scripts/                        # Dataset construction pipeline
│   ├── 01_construct_question_bank.py
│   ├── 02_label_tangible_questions.py
│   ├── 03_rephrase_questions.py
│   ├── 04_generate_images.py
│   ├── 05_generate_mcqs.py
│   └── 06_train_test_split.py
│
├── evaluation/                     # Model evaluation
│   ├── run_evaluation.py           # Template for running VLM inference
│   └── score_results.py            # Score model outputs
│
├── analysis/                       # Results analysis
│   └── analyze_results.py          # Generate tables and figures
│
├── data/                           # Dataset files (from HF snapshot)
│   ├── README.md                   # Dataset card
│   ├── artifacts/                  # Canonical JSON artifacts
│   ├── images/                     # PNG images
│   ├── mcq_split/                  # HF dataset config (train/test)
│   └── question_bank_with_images/  # HF dataset config (long format)
│
├── results/                        # Evaluation results (created on run)
├── figures/                        # Analysis outputs (created on run)
├── logs/                           # Logs (created on run)
└── batch_results/                  # OpenAI batch outputs (created on run)
```

## 🚀 Quick Start

### Installation

This repo uses **conda** for environment management.

```bash
# Clone the repository
git clone https://github.com/Social-AI-Studio/BLEnD-Vis.git
cd BLEnD-Vis

# Create and activate a conda environment
conda create -n blend-vis python=3.10 -y
conda activate blend-vis

# Install dependencies
pip install -r requirements.txt

# If you will run VLM evaluation, install PyTorch for your system.
# Choose ONE of the following (examples):
# CPU-only (safe default):
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
# CUDA 12.1:
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Download the Dataset

The full dataset is available on Hugging Face:

```bash
# Option 1: Using huggingface_hub
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Incomple/BLEnD-Vis', repo_type='dataset', local_dir='data/', local_dir_use_symlinks=False)"

# Option 2: Manual download from Hugging Face
# Visit: https://huggingface.co/datasets/Incomple/BLEnD-Vis
```

After download, the canonical JSON artifacts are in `data/artifacts/` and images are in `data/images/`.

### Run Evaluation (Quick Test)

```bash
# Score pre-computed results
python evaluation/score_results.py \
    --input results/zero_shot/my_model_vqa_results.json \
    --output results/zero_shot/my_model_vqa_score.json

# Generate analysis tables and figures
python analysis/analyze_results.py \
    --results_dir results/zero_shot/ \
    --mcq_file data/artifacts/generated_mcqs_with_images_split_unambiguous.json \
    --output_dir figures/
```

If you plan to run model inference (not just scoring), ensure `torch` and `transformers` are installed (see Installation above).

## 📊 Dataset Construction Pipeline

To reproduce the dataset from scratch (creates `data/raw`, `data/processed`, `data/splits`):

### Step 1: Construct Question Bank

```bash
python scripts/01_construct_question_bank.py \
    --output data/raw/preliminary_question_bank.json
```

### Step 2: Label Tangible Questions

Identifies which questions can be visually represented. This step outputs two files:
- `tangible_question_bank.json`: All questions with tangibility labels
- `filtered_tangible_question_bank.json`: Only tangible, non-entity-specific questions (used by subsequent steps)

```bash
# Requires OPENAI_API_KEY in .env
python scripts/02_label_tangible_questions.py \
    --input data/raw/preliminary_question_bank.json \
    --output data/processed/tangible_question_bank.json \
    --debug  # Use --debug for testing with small subset
```

### Step 3: Rephrase Questions

Rephrases questions to make the cultural concept the subject.

```bash
# Requires OPENAI_API_KEY in .env
python scripts/03_rephrase_questions.py \
    --input data/processed/filtered_tangible_question_bank.json \
    --output data/processed/filtered_tangible_question_bank_rephrased.json \
    --debug  # Use --debug for testing
```

### Step 4: Generate Images

Generates images for each cultural concept.

```bash
# Requires GEMINI_API_KEY in .env
python scripts/04_generate_images.py \
    --input data/processed/filtered_tangible_question_bank_rephrased.json \
    --output_dir data/images/ \
    --output_json data/processed/question_bank_with_image_paths.json \
    --debug  # Use --debug for testing
```

### Step 5: Generate MCQs

Creates MCQ instances with distractors.

```bash
python scripts/05_generate_mcqs.py \
    --input data/processed/question_bank_with_image_paths.json \
    --output data/processed/generated_mcqs_with_images.json \
    --num_choices 4 \
    --max_mcqs_per_answer 5
```

### Step 6: Create Train/Test Split

```bash
python scripts/06_train_test_split.py \
    --input data/processed/generated_mcqs_with_images.json \
    --output data/splits/generated_mcqs_with_images_split.json \
    --test_ratio 0.2 \
    --seed 42
```

## 🔬 Model Evaluation

### Running Inference

Use the unified runner in `evaluation/run_model_eval.py`:

```bash
python evaluation/run_model_eval.py \
    --input data/artifacts/generated_mcqs_with_images_split_unambiguous.json \
    --output results/zero_shot/qwen2.5_vqa_results.json \
    --task vqa \
    --model_family qwen2.5-vl \
    --model_id Qwen/Qwen2.5-VL-7B-Instruct
```

If you generated the dataset from scratch, use `data/splits/generated_mcqs_with_images_split.json` instead.

Supported `--model_family` values:

| Family | Example `--model_id` |
| --- | --- |
| `openrouter` | `openai/gpt-4o` |
| `qwen2.5-vl` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `molmo` | `allenai/Molmo-7B-D-0924` |
| `internvl` | `OpenGVLab/InternVL-Chat-V1-5` |
| `deepseek-vl2` | `deepseek-ai/deepseek-vl2-small` |
| `kimi` | `moonshotai/Kimi-VL-A3B-Instruct` |
| `llava` | `llava-hf/llava-v1.6-vicuna-7b-hf` |
| `llama-vision` | `meta-llama/Llama-3.2-11B-Vision-Instruct` |
| `nvila` | `turing-motors/Heron-NVILA-Lite-2B` |

Notes:
- `openrouter` requires `OPENROUTER_API_KEY` in `.env`.
- `qwen2.5-vl` requires `qwen-vl-utils` (`pip install qwen-vl-utils`).
- Some models require `trust_remote_code=True` and sufficient GPU memory.

### Scoring Results

```bash
python evaluation/score_results.py \
    --input results/zero_shot/my_model_vqa_results.json \
    --output results/zero_shot/my_model_vqa_score.json
```

### Expected Output Format

Each result file should be a JSON list with entries:
```json
[
  {
    "MCQID": "Al-en-01_1",
    "output": "{\"answer_choice\":\"D\"}",
    "answer_idx": "D",
    "correct": true
  },
  ...   
]
```

## 📈 Results Analysis

Generate tables and figures from the paper:

```bash
python analysis/analyze_results.py \
    --results_dir results/zero_shot/ \
    --mcq_file data/artifacts/generated_mcqs_with_images_split_unambiguous.json \
    --output_dir figures/ \
    --save_tables  # Optional: save tables to CSV
```

To analyze specific models or splits:

```bash
python analysis/analyze_results.py \
    --results_dir results/zero_shot/ \
    --mcq_file data/artifacts/generated_mcqs_with_images_split_unambiguous.json \
    --output_dir figures/ \
    --split test \
    --models "GPT-4o,Qwen2.5-VL-7B"
```

## 🗂️ Data Format Reference

### MCQ Instance

```json
{
  "MCQID": "Al-en-01_1",
  "ID": "Al-en-01",
  "country": "West Java",
  "topic": "Food",
  "question_template": "What is a common snack for preschool kids in {country}?",
  "prompt": "What is a common snack for preschool kids in West Java? ... Answer:",
  "rephrased_question_template": "For which country/region is {answer} a common snack for preschool kids?",
  "rephrased_prompt": "For which country/region is jelly a common snack...? ... Answer:",
  "image_prompt": "For which country/region is this snack a common snack...? ... Answer:",
  "image_placeholder": "this snack",
  "choices_dict": {"A": "toast", "B": "candy", "C": "mashed potato rice", "D": "jelly"},
  "choice_countries_dict": {"A": "Greece", "B": "North Korea", "C": "Assam", "D": "West Java"},
  "answer_idx": "D",
  "image_path": "images/Al-en-01_JB_jelly.png"
}
```

### Region Codes

| Code | Region |
|------|--------|
| DZ | Algeria |
| AS | Assam |
| AZ | Azerbaijan |
| CN | China |
| ET | Ethiopia |
| GR | Greece |
| ID | Indonesia |
| IR | Iran |
| MX | Mexico |
| KP | North Korea |
| NG | Northern Nigeria |
| KR | South Korea |
| ES | Spain |
| GB | UK |
| US | US |
| JB | West Java |

## 🔧 Environment Variables

Create a `.env` file in the root directory:

```bash
# Required for Steps 2-3 (OpenAI Batch API)
OPENAI_API_KEY=your_openai_api_key

# Required for Step 4 (Image Generation)
GEMINI_API_KEY=your_gemini_api_key

# Alternative for Step 4 (OpenRouter)
OPENROUTER_API_KEY=your_openrouter_api_key
```

## 📄 Citation

If you use this dataset or code, please cite:

```bibtex
@misc{tan2025blendvis,
    title        = {BLEnD-Vis: Benchmarking Multimodal Cultural Understanding in Vision Language Models},
    author       = {Bryan Chen Zhengyu Tan and Weihua Zheng and Zhengyuan Liu and Nancy F. Chen and Hwaran Lee and Kenny Tsu Wei Choo and Roy Ka-Wei Lee},
    year         = {2025},
    eprint       = {2510.11178},
    archivePrefix= {arXiv},
    primaryClass = {cs.CV},
    url          = {https://arxiv.org/abs/2510.11178}
}
```

## 👥 Authors

- Bryan Chen Zhengyu Tan (SUTD; I2R, A*STAR)
- Weihua Zheng (SUTD; I2R, A*STAR)
- Zhengyuan Liu (I2R, A*STAR)
- Nancy F. Chen (I2R, A*STAR)
- Hwaran Lee (Sogang University)
- Kenny Tsu Wei Choo (SUTD)
- Roy Ka-Wei Lee (SUTD)

Bryan Chen Zhengyu Tan and Weihua Zheng contributed equally.

## 📜 License

Code in this repo is licensed under Apache 2.0 (see [LICENSE](LICENSE)). The dataset snapshot under `data/` follows the MIT license (see `data/README.md`).

## 🙏 Acknowledgments

- This work extends the [BLEnD](https://github.com/nayeon212/BLEnD) benchmark
- Image generation powered by Google Gemini
- Question rephrasing via OpenAI GPT-4o

## 📧 Contact

For questions or issues, please open a GitHub issue.

Corresponding author (paper): Bryan Chen Zhengyu Tan.
