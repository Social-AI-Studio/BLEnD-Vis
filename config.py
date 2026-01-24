# BLEnD-VIS Configuration
"""
Global configuration for the BLEnD-VIS dataset construction and evaluation pipeline.
"""

from pathlib import Path

# =============================================================================
# PROJECT METADATA
# =============================================================================
# Paper (arXiv)
ARXIV_ID = "2510.11178"
PAPER_URL = f"https://arxiv.org/abs/{ARXIV_ID}"

# Dataset (Hugging Face)
HF_DATASET_REPO_ID = "Incomple/BLEnD-Vis"
HF_DATASET_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO_ID}"

# =============================================================================
# DIRECTORY STRUCTURE
# =============================================================================
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
IMAGES_DIR = DATA_DIR / "images"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT_DIR / "results"
ZERO_SHOT_RESULTS_DIR = RESULTS_DIR / "zero_shot"
FINETUNED_RESULTS_DIR = RESULTS_DIR / "finetuned"
FIGURES_DIR = ROOT_DIR / "figures"
LOGS_DIR = ROOT_DIR / "logs"
BATCH_RESULTS_DIR = ROOT_DIR / "batch_results"

# =============================================================================
# REGION MAPPING
# =============================================================================
REGION_CODES = {
    'DZ': 'Algeria',
    'AS': 'Assam',
    'AZ': 'Azerbaijan',
    'CN': 'China',
    'ET': 'Ethiopia',
    'GR': 'Greece',
    'ID': 'Indonesia',
    'IR': 'Iran',
    'MX': 'Mexico',
    'KP': 'North_Korea',
    'NG': 'Northern_Nigeria',
    'KR': 'South_Korea',
    'ES': 'Spain',
    'GB': 'UK',
    'US': 'US',
    'JB': 'West_Java'
}

# Reverse mapping (region name → code)
REGION_CODES_REVERSED = {v: k for k, v in REGION_CODES.items()}
# Handle underscore/space variations
REGION_CODES_REVERSED.update({
    'North Korea': 'KP',
    'Northern Nigeria': 'NG', 
    'South Korea': 'KR',
    'West Java': 'JB'
})

# All region names (with underscores for consistency)
ALL_REGION_NAMES = list(REGION_CODES.values())

# =============================================================================
# MODEL CONFIGURATION (for analysis)
# =============================================================================
MODEL_NAME_MAPPING = {
    'deepseek_vl2_small': 'DeepSeek-VL2-small-2.8B',
    'InternVL_3_8B': 'InternVL3-8B',
    'llama3_11B': 'Llama-3.2-Vision-11B',
    'llama3.2': 'Llama-3.2-Vision-11B',
    'llava_1.6_7B': 'LLaVA-1.6-7B',
    'llava_1.6_13B': 'LLaVA-1.6-13B',
    'molmo_7B': 'Molmo-7B-D',
    'nvila_2B': 'NVILA-2B',
    'paligemma2_10B': 'PaliGemma2-10B',
    'paligemma': 'PaliGemma2-10B',
    'qwen2.5_7B': 'Qwen2.5-VL-7B',
    'qwen2.5_32B': 'Qwen2.5-VL-32B',
    'kimi_2.8B': 'Kimi-VL-2.8B',
    'gpt4o': 'GPT-4o'
}

MODEL_FAMILIES = {
    'DeepSeek': ['DeepSeek-VL2-small-2.8B'],
    'Qwen': ['Qwen2.5-VL-7B', 'Qwen2.5-VL-32B'],
    'LLaVA': ['LLaVA-1.6-7B', 'LLaVA-1.6-13B'],
    'Llama': ['Llama-3.2-Vision-11B'],
    'InternVL': ['InternVL3-8B'],
    'Molmo': ['Molmo-7B-D'],
    'NVILA': ['NVILA-2B'],
    'PaliGemma': ['PaliGemma2-10B'],
    'Kimi': ['Kimi-VL-2.8B'],
    'GPT': ['GPT-4o']
}

# =============================================================================
# DATASET CONSTRUCTION DEFAULTS
# =============================================================================
DEFAULT_TEST_RATIO = 0.2
DEFAULT_RANDOM_SEED = 42
DEFAULT_NUM_CHOICES = 4
DEFAULT_MAX_MCQS_PER_ANSWER = 5

# =============================================================================
# API CONFIGURATION
# =============================================================================
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash-exp-image-generation"
DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash-image-preview"

# Batch API settings
BATCH_POLL_INTERVAL = 30  # seconds
MAX_RETRIES = 3


def get_region_code(region_name: str) -> str:
    """Get region code from region name."""
    return REGION_CODES_REVERSED.get(region_name, 
           REGION_CODES_REVERSED.get(region_name.replace(' ', '_'), f"XX"))


def get_region_name(region_code: str) -> str:
    """Get region name from region code."""
    return REGION_CODES.get(region_code, f"Unknown_{region_code}")


def ensure_dirs():
    """Create all necessary directories."""
    for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, IMAGES_DIR, SPLITS_DIR,
                     ZERO_SHOT_RESULTS_DIR, FINETUNED_RESULTS_DIR, 
                     FIGURES_DIR, LOGS_DIR, BATCH_RESULTS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
