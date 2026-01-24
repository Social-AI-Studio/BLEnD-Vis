#!/usr/bin/env python3
"""
Evaluation Runner: Run VLM Inference on BLEnD-VIS Dataset

This script serves as a template for running VLM inference on the MCQ dataset.
You should customize the `run_vlm_inference` function for your specific model.

Usage:
    python evaluation/run_evaluation.py \
        --input data/processed/generated_mcqs_split.json \
        --output results/my_model_vqa_results.json \
        --model_name my_model \
        --task vqa \
        --split test
        
Task types:
    - original: Original MCQ prompt with country name in question
    - rephrased: Text-only rephrased question (no country name)
    - vqa: Image-based question with image and rephrased prompt
"""

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Optional

from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RESULTS_DIR, IMAGES_DIR, ensure_dirs


def load_image_as_base64(image_path: str) -> Optional[str]:
    """Load image and convert to base64 string."""
    try:
        full_path = IMAGES_DIR / image_path
        if not full_path.exists():
            return None
        
        with open(full_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def run_vlm_inference(
    prompt: str,
    image_path: Optional[str] = None,
    model_name: str = "example_model"
) -> str:
    """
    Run VLM inference on a single example.
    
    CUSTOMIZE THIS FUNCTION for your specific model/API.
    
    Args:
        prompt: The text prompt to send to the model
        image_path: Optional path to the image (relative to IMAGES_DIR)
        model_name: Name of the model to use
        
    Returns:
        The model's raw output string
        
    Example implementations:
    
    1. OpenAI GPT-4o:
        from openai import OpenAI
        client = OpenAI()
        
        messages = [{"role": "user", "content": []}]
        messages[0]["content"].append({"type": "text", "text": prompt})
        
        if image_path:
            image_data = load_image_as_base64(image_path)
            if image_data:
                messages[0]["content"].append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_data}"}
                })
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=256
        )
        return response.choices[0].message.content
        
    2. Local model with transformers:
        from transformers import AutoModelForCausalLM, AutoProcessor
        
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        if image_path:
            image = Image.open(IMAGES_DIR / image_path)
            inputs = processor(prompt, image, return_tensors="pt")
        else:
            inputs = processor(prompt, return_tensors="pt")
        
        outputs = model.generate(**inputs, max_new_tokens=256)
        return processor.decode(outputs[0], skip_special_tokens=True)
    """
    # Placeholder implementation - replace with actual model call
    raise NotImplementedError(
        "Please implement run_vlm_inference() for your specific model. "
        "See the docstring for example implementations."
    )


def get_prompt_for_task(mcq: dict, task: str) -> str:
    """Get the appropriate prompt for the task type."""
    if task == "original":
        return mcq.get("prompt", "")
    elif task == "rephrased":
        return mcq.get("rephrased_prompt", "")
    elif task == "vqa":
        return mcq.get("image_prompt", "")
    else:
        raise ValueError(f"Unknown task type: {task}")


def needs_image(task: str) -> bool:
    """Check if task type requires an image."""
    return task == "vqa"


def main():
    parser = argparse.ArgumentParser(description="Run VLM evaluation on BLEnD-VIS")
    parser.add_argument("--input", type=str, required=True, help="Input MCQ split JSON")
    parser.add_argument("--output", type=str, required=True, help="Output results JSON")
    parser.add_argument("--model_name", type=str, required=True, help="Model identifier")
    parser.add_argument("--task", type=str, choices=["original", "rephrased", "vqa"], 
                        required=True, help="Task type")
    parser.add_argument("--split", type=str, choices=["train", "test", "all"],
                        default="test", help="Dataset split to use")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output")
    args = parser.parse_args()
    
    ensure_dirs()
    
    # Load dataset
    print(f"Loading MCQs from {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle split/all formats
    if isinstance(data, dict):
        if args.split == "all":
            mcqs = data.get("train", []) + data.get("test", [])
        else:
            mcqs = data.get(args.split, [])
    else:
        mcqs = data
    
    print(f"Loaded {len(mcqs)} MCQ instances")
    
    if args.limit:
        mcqs = mcqs[:args.limit]
        print(f"Limited to {len(mcqs)} examples")
    
    # Load existing results if resuming
    existing_ids = set()
    existing_results = []
    if args.resume and Path(args.output).exists():
        with open(args.output, 'r', encoding='utf-8') as f:
            existing_results = json.load(f)
        existing_ids = {r["MCQID"] for r in existing_results}
        print(f"Resuming: found {len(existing_ids)} existing results")
    
    # Run inference
    results = existing_results.copy()
    use_image = needs_image(args.task)
    
    for mcq in tqdm(mcqs, desc=f"Running {args.task} inference"):
        mcq_id = mcq.get("MCQID")
        if mcq_id in existing_ids:
            continue
        
        prompt = get_prompt_for_task(mcq, args.task)
        image_path = mcq.get("image_path") if use_image else None
        
        # Skip if image is required but missing/invalid
        if use_image:
            if not image_path or image_path == "MISSING":
                print(f"Warning: Skipping {mcq_id} - missing image")
                continue
            if not (IMAGES_DIR / image_path).exists():
                print(f"Warning: Skipping {mcq_id} - image not found: {image_path}")
                continue
        
        try:
            output = run_vlm_inference(prompt, image_path, args.model_name)
            
            results.append({
                "MCQID": mcq_id,
                "output": output,
                "answer_idx": mcq.get("answer_idx"),
                "task_type": args.task,
                "model": args.model_name
            })
        except Exception as e:
            print(f"Error processing {mcq_id}: {e}")
            continue
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()
