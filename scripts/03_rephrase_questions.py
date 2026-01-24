#!/usr/bin/env python3
"""
Step 3: Rephrase Questions

This script rephrases question templates so that the answer becomes the subject
and the question asks for the country/region. Uses OpenAI Batch API.

Usage:
    python scripts/03_rephrase_questions.py \
        --input data/processed/filtered_tangible_question_bank.json \
        --output data/processed/filtered_tangible_question_bank_rephrased.json \
        --debug  # Optional: test with small subset
"""

import argparse
import copy
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PROCESSED_DATA_DIR, BATCH_RESULTS_DIR, ensure_dirs
from prompts import construct_qn_rephrase_prompt_v2
from utils import submit_and_retrieve_batch


IMAGE_PLACEHOLDER_SEP = "[IMAGE_PLACEHOLDER_SEP]"


def prepare_rephrase_batch(
    question_bank: List[Dict],
    model_name: str = "gpt-4o",
    temperature: float = 0.2,
    max_tokens: int = 256,
    debug: bool = False,
    debug_limit: int = 5
) -> Tuple[List[Dict], Dict]:
    """
    Prepare batch tasks for question rephrasing.
    
    Args:
        question_bank: List of question dictionaries
        model_name: OpenAI model to use
        temperature: Model temperature
        max_tokens: Max tokens per response
        debug: If True, process only debug_limit samples
        debug_limit: Number of samples in debug mode
        
    Returns:
        Tuple of (tasks, custom_map)
    """
    tasks = []
    custom_map = {}
    items_processed = 0
    
    data_iter = question_bank
    if debug:
        valid_items = [
            item for item in question_bank
            if item.get("question") and isinstance(item.get("answers"), dict) and item.get("answers")
        ]
        if len(valid_items) < debug_limit:
            print(f"Warning: only {len(valid_items)} valid items found for debug mode.")
        data_iter = valid_items

    for idx, item in enumerate(tqdm(data_iter, desc="Preparing tasks")):
        if debug and items_processed >= debug_limit:
            print(f"\nDebug mode: Reached limit of {debug_limit} items")
            break
        
        question_id = item.get("ID", f"unknown_{idx}")
        question_template = item.get("question")
        answers_dict = item.get("answers")
        
        if not question_template or not isinstance(answers_dict, dict):
            print(f"Skipping {question_id}: missing question or answers")
            continue
        
        prompt = construct_qn_rephrase_prompt_v2(question_template, answers_dict)
        cid = str(uuid.uuid4())
        
        job = {
            "custom_id": cid,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]
            }
        }
        
        tasks.append(job)
        custom_map[cid] = (idx, question_id)
        items_processed += 1
    
    return tasks, custom_map


def parse_rephrase_results(
    batch_results: List[Dict],
    custom_map: Dict,
    question_bank: List[Dict]
) -> List[Dict]:
    """
    Parse batch results and add rephrased templates to question bank.
    
    Args:
        batch_results: Results from batch API
        custom_map: Mapping from custom IDs to indices
        question_bank: Original question bank
        
    Returns:
        Augmented question bank with rephrased fields
    """
    augmented = copy.deepcopy(question_bank)
    
    for result in tqdm(batch_results, desc="Processing results"):
        cid = result.get("custom_id")
        if cid not in custom_map:
            continue
        
        idx, question_id = custom_map[cid]
        if idx >= len(augmented):
            continue
        
        target = augmented[idx]
        target["rephrased_question_template"] = "ERROR_DEFAULT"
        target["image_placeholder"] = "ERROR_DEFAULT"
        
        # Check for API errors
        if result.get("error"):
            error_msg = result["error"].get("message", "Unknown error")
            print(f"API error for {question_id}: {error_msg}")
            target["rephrased_question_template"] = "ERROR_API"
            target["image_placeholder"] = "ERROR_API"
            continue
        
        # Extract content
        response_body = result.get("response", {}).get("body", {})
        choices = response_body.get("choices", [])
        if not choices:
            target["rephrased_question_template"] = "ERROR_NO_CHOICES"
            target["image_placeholder"] = "ERROR_NO_CHOICES"
            continue
        
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            target["rephrased_question_template"] = "ERROR_EMPTY"
            target["image_placeholder"] = "ERROR_EMPTY"
            continue
        
        # Parse the response
        parts = content.split(IMAGE_PLACEHOLDER_SEP)
        if len(parts) == 2:
            rephrased = parts[0].strip()
            placeholder = parts[1].strip()
            
            # Validate
            if "{answer}" in rephrased and placeholder and len(placeholder.split()) <= 10:
                target["rephrased_question_template"] = rephrased
                target["image_placeholder"] = placeholder
            else:
                if "{answer}" not in rephrased:
                    print(f"Missing {{answer}} in {question_id}")
                    target["rephrased_question_template"] = f"ERROR_MISSING_PLACEHOLDER: {rephrased}"
                else:
                    target["rephrased_question_template"] = rephrased
                
                if not placeholder or len(placeholder.split()) > 10:
                    print(f"Invalid placeholder in {question_id}")
                    target["image_placeholder"] = f"ERROR_INVALID: {placeholder}"
                else:
                    target["image_placeholder"] = placeholder
        else:
            print(f"Bad format for {question_id}: no separator found")
            target["rephrased_question_template"] = "ERROR_BAD_FORMAT"
            target["image_placeholder"] = "ERROR_BAD_FORMAT"
    
    return augmented


def main():
    parser = argparse.ArgumentParser(description="Rephrase question templates")
    parser.add_argument("--input", type=str, required=True, help="Input question bank JSON")
    parser.add_argument("--output", type=str, required=True, help="Output JSON with rephrased templates")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model to use")
    parser.add_argument("--debug", action="store_true", help="Run on small subset")
    parser.add_argument("--debug_limit", type=int, default=5, help="Number of items in debug mode")
    args = parser.parse_args()
    
    ensure_dirs()
    load_dotenv()
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment")
        sys.exit(1)
    
    client = OpenAI(api_key=api_key)
    
    # Load question bank
    print(f"Loading question bank from {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        question_bank = json.load(f)
    print(f"Loaded {len(question_bank)} questions")
    
    # Prepare and submit batch
    tasks, custom_map = prepare_rephrase_batch(
        question_bank, 
        model_name=args.model, 
        debug=args.debug,
        debug_limit=args.debug_limit
    )
    print(f"Prepared {len(tasks)} tasks")
    
    batch_name = f"rephrase_{'debug' if args.debug else 'full'}"
    results = submit_and_retrieve_batch(
        tasks, batch_name, client,
        output_dir=str(BATCH_RESULTS_DIR)
    )
    print(f"Received {len(results)} results")
    
    # Parse results
    augmented = parse_rephrase_results(results, custom_map, question_bank)
    
    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(augmented, f, indent=2, ensure_ascii=False)
    
    # Summary
    success_count = sum(
        1 for q in augmented 
        if q.get("rephrased_question_template", "").startswith("ERROR") == False
        and "{answer}" in q.get("rephrased_question_template", "")
    )
    print(f"\nSummary: {success_count}/{len(augmented)} successfully rephrased")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
