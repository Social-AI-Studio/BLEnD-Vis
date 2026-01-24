#!/usr/bin/env python3
"""
Step 2: Label Tangible Questions

This script identifies which questions can be visually represented (tangible)
using the OpenAI Batch API for efficient processing.

Usage:
    python scripts/02_label_tangible_questions.py \
        --input data/raw/preliminary_question_bank.json \
        --output data/processed/tangible_question_bank.json \
        --debug  # Optional: test with small subset
"""

import argparse
import json
import os
import re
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
from prompts import construct_tangibility_prompt
from utils import submit_and_retrieve_batch


def prepare_tangibility_batch(
    question_bank: List[Dict],
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    max_tokens: int = 256,
    debug: bool = False
) -> Tuple[List[Dict], Dict]:
    """
    Prepare batch tasks for tangibility classification.
    
    Args:
        question_bank: List of question dictionaries
        model_name: OpenAI model to use
        temperature: Model temperature
        max_tokens: Max tokens per response
        debug: If True, process only 5 samples
        
    Returns:
        Tuple of (tasks, custom_map) where custom_map maps job IDs to indices
    """
    tasks = []
    custom_map = {}
    
    data_iter = question_bank
    if debug:
        import random
        debug_limit = 5
        valid_items = [
            item for item in question_bank
            if item.get("question") and isinstance(item.get("answers"), dict) and item.get("answers")
        ]
        if len(valid_items) < debug_limit:
            print(f"Warning: only {len(valid_items)} valid items found for debug mode.")
        sample_size = min(debug_limit, len(valid_items))
        data_iter = random.sample(valid_items, sample_size)
        print(f"Debug mode: processing {len(data_iter)} samples")
    
    for idx, item in enumerate(tqdm(data_iter, desc="Preparing tasks")):
        question_id = item.get("ID", f"unknown_{idx}")
        question_template = item.get("question", "")
        answers_dict = item.get("answers", {})
        
        if not question_template or not answers_dict:
            continue
        
        prompt = construct_tangibility_prompt(question_template, answers_dict)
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
    
    return tasks, custom_map


def parse_tangibility_results(
    batch_results: List[Dict],
    custom_map: Dict,
    question_bank: List[Dict]
) -> List[Dict]:
    """
    Parse batch results and add tangibility info to question bank.
    
    Args:
        batch_results: Results from batch API
        custom_map: Mapping from custom IDs to indices
        question_bank: Original question bank
        
    Returns:
        Augmented question bank with tangibility fields
    """
    import copy
    augmented = copy.deepcopy(question_bank)
    
    for result in tqdm(batch_results, desc="Processing results"):
        cid = result.get("custom_id")
        if cid not in custom_map:
            continue
        
        idx, question_id = custom_map[cid]
        if idx >= len(augmented):
            continue
        
        # Extract response content
        response_body = result.get("response", {}).get("body", {})
        choices = response_body.get("choices", [])
        if not choices:
            augmented[idx]["is_tangible"] = False
            augmented[idx]["tangibility_reason"] = "No response"
            augmented[idx]["specific_entity"] = False
            continue
        
        content = choices[0].get("message", {}).get("content", "")
        
        # Parse JSON from response
        try:
            # Handle markdown code blocks
            if content.startswith("```"):
                content = re.sub(r'```\w*\n?', '', content).strip()
            
            # Find JSON
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                augmented[idx]["is_tangible"] = data.get("is_tangible", False)
                augmented[idx]["tangibility_reason"] = data.get("reason", "")
                augmented[idx]["specific_entity"] = data.get("specific_entity", False)
            else:
                raise ValueError("No JSON found")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Warning: Could not parse response for {question_id}: {e}")
            augmented[idx]["is_tangible"] = False
            augmented[idx]["tangibility_reason"] = "Parse error"
            augmented[idx]["specific_entity"] = False
    
    return augmented


def main():
    parser = argparse.ArgumentParser(description="Label questions for tangibility")
    parser.add_argument("--input", type=str, required=True, help="Input question bank JSON")
    parser.add_argument("--output", type=str, required=True, help="Output JSON with tangibility labels")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model to use")
    parser.add_argument("--debug", action="store_true", help="Run on small subset")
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
    tasks, custom_map = prepare_tangibility_batch(
        question_bank, model_name=args.model, debug=args.debug
    )
    print(f"Prepared {len(tasks)} tasks")

    if not tasks:
        print("No valid tasks to submit. Check input data or disable --debug.")
        return
    
    batch_name = f"tangibility_{'debug' if args.debug else 'full'}"
    results = submit_and_retrieve_batch(
        tasks, batch_name, client, 
        output_dir=str(BATCH_RESULTS_DIR)
    )
    print(f"Received {len(results)} results")
    
    # Parse results
    augmented = parse_tangibility_results(results, custom_map, question_bank)
    
    # Save full results (with all questions labeled)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(augmented, f, indent=2, ensure_ascii=False)
    
    # Also save filtered version (only tangible, non-specific-entity questions)
    filtered = [
        q for q in augmented 
        if q.get("is_tangible", False) and not q.get("specific_entity", False)
    ]
    filtered_path = output_path.parent / f"filtered_{output_path.name}"
    with open(filtered_path, 'w', encoding='utf-8') as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)
    
    # Summary
    tangible_count = sum(1 for q in augmented if q.get("is_tangible", False))
    print(f"\nSummary: {tangible_count}/{len(augmented)} questions are tangible "
          f"({tangible_count/len(augmented)*100:.1f}%)")
    print(f"Saved full results to {output_path}")
    print(f"Saved filtered ({len(filtered)} tangible, non-entity questions) to {filtered_path}")


if __name__ == "__main__":
    main()
