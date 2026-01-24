#!/usr/bin/env python3
"""
Step 1: Construct Question Bank from BLEnD Dataset

This script loads the BLEnD annotations and SAQ datasets from Hugging Face
and creates a consolidated question bank with templates and answers per region.

Based on the original notebook: original_scripts/1_construct_prelimary_qn_bank.ipynb

Usage:
    python scripts/01_construct_question_bank.py --output data/raw/preliminary_question_bank.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RAW_DATA_DIR, REGION_CODES, ensure_dirs


# All region splits in the BLEnD dataset
REGION_SPLITS = ['DZ', 'AS', 'AZ', 'CN', 'ET', 'GR', 'ID', 'IR', 'MX', 'KP', 'NG', 'KR', 'ES', 'GB', 'US', 'JB']


def load_blend_annotations() -> dict:
    """
    Load BLEnD annotations from Hugging Face using streaming mode.
    Returns a dict keyed by region code.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        sys.exit(1)
    
    print("Loading BLEnD annotations from Hugging Face...")
    ann_dict = {}
    
    for split in tqdm(REGION_SPLITS, desc="Loading region splits"):
        try:
            dataset = load_dataset("nayeon212/BLEnD", "annotations", split=split, streaming=True)
            # Take up to 1000 records per split (matches original notebook)
            records = list(dataset.take(1000))
            ann_dict[split] = records
            print(f"  Loaded {len(records)} records from split {split}")
        except Exception as e:
            print(f"  Warning: Could not load split {split}: {e}")
            ann_dict[split] = []
    
    return ann_dict


def load_blend_saq() -> dict:
    """
    Load BLEnD SAQ (short-answer-questions) from Hugging Face.
    Returns a dict keyed by region code.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        sys.exit(1)
    
    print("Loading BLEnD SAQ from Hugging Face...")
    saq_dict = {}
    
    for split in tqdm(REGION_SPLITS, desc="Loading SAQ splits"):
        try:
            dataset = load_dataset("nayeon212/BLEnD", "short-answer-questions", split=split, streaming=True)
            records = list(dataset.take(1000))
            saq_dict[split] = records
        except Exception as e:
            print(f"  Warning: Could not load SAQ split {split}: {e}")
            saq_dict[split] = []
    
    return saq_dict


def construct_question_bank(output_path: Path) -> None:
    """
    Load BLEnD dataset from Hugging Face and create question bank.
    
    The approach matches the original notebook:
    1. Load annotations for each region split
    2. Use one region (DZ) as the template source
    3. For each question, collect answers from all regions
    """
    # Load datasets
    ann_dict = load_blend_annotations()
    saq_dict = load_blend_saq()
    
    # Check that we have data
    total_annotations = sum(len(v) for v in ann_dict.values())
    print(f"\nLoaded {total_annotations} total annotation records")
    
    if total_annotations == 0:
        print("ERROR: No annotations were loaded. Please check network connection and dataset availability.")
        sys.exit(1)
    
    # Create SAQ lookup for topics (by ID within each region)
    # We'll create a global ID -> Topic map
    id_to_topic = {}
    for region_code, records in saq_dict.items():
        for record in records:
            qid = record.get("ID")
            topic = record.get("Topic", record.get("topic", "Unknown"))
            if qid and qid not in id_to_topic:
                id_to_topic[qid] = topic
    
    print(f"Found topics for {len(id_to_topic)} question IDs")
    
    # Use Algeria (DZ) as the template source region
    template_region = 'DZ'
    template_records = ann_dict.get(template_region, [])
    
    if not template_records:
        print(f"ERROR: No records found for template region {template_region}")
        sys.exit(1)
    
    print(f"\nUsing {len(template_records)} questions from {template_region} as templates")
    
    # Build question bank
    question_bank = []
    
    for record in tqdm(template_records, desc="Building question bank"):
        question_id = record.get("ID")
        if not question_id:
            continue
        
        # Get the English question from the template region
        full_english_question = record.get("en_question", "")
        if not full_english_question:
            continue
        
        # Clean the question (remove "Answer:" suffix if present)
        cleaned_question = re.sub(
            r'\s*Without any explanation.*Answer:$', 
            '', 
            full_english_question, 
            flags=re.DOTALL | re.IGNORECASE
        ).strip()
        
        # Create template by replacing the region name with {country}
        template_region_name = REGION_CODES.get(template_region, "Algeria")
        template_question = cleaned_question.replace(template_region_name, "{country}")
        
        # Get topic from SAQ lookup
        topic = id_to_topic.get(question_id, "Unknown")
        
        # Collect answers from all regions
        answers_dict = {}
        
        for region_code in REGION_SPLITS:
            region_records = ann_dict.get(region_code, [])
            
            # Find matching question by ID
            matched = next((r for r in region_records if r.get("ID") == question_id), None)
            if not matched:
                answers_dict[region_code] = []
                continue
            
            # Get annotations from the matched record
            ann_list = matched.get("annotations", [])
            if not ann_list:
                answers_dict[region_code] = []
                continue
            
            # Find the annotation with the highest count (most agreed-upon answer)
            counts = [a.get("count", 0) for a in ann_list]
            if not counts:
                answers_dict[region_code] = []
                continue
            
            max_count = max(counts)
            
            # If all counts are 1, there's no clear winner - skip
            if max_count <= 1:
                answers_dict[region_code] = []
                continue
            
            # Get the best answer(s)
            idx = counts.index(max_count)
            best_annotation = ann_list[idx]
            en_answers = best_annotation.get("en_answers", [])
            
            if en_answers:
                # Store as a list of answer strings
                answers_dict[region_code] = en_answers if isinstance(en_answers, list) else [en_answers]
            else:
                answers_dict[region_code] = []
        
        # Only include questions that have at least some valid answers
        valid_answer_count = sum(1 for v in answers_dict.values() if v)
        if valid_answer_count < 2:
            continue
        
        question_bank.append({
            'ID': question_id,
            'topic': topic,
            'question': template_question,
            'answers': answers_dict
        })
    
    print(f"\nCreated question bank with {len(question_bank)} questions")
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(question_bank, f, indent=2, ensure_ascii=False)
    
    print(f"Saved to {output_path}")
    
    # Print sample
    if question_bank:
        print("\nSample question:")
        sample = question_bank[0]
        print(f"  ID: {sample['ID']}")
        print(f"  Topic: {sample['topic']}")
        print(f"  Question: {sample['question']}")
        regions_with_answers = [k for k, v in sample['answers'].items() if v]
        print(f"  Regions with answers: {regions_with_answers}")


def main():
    parser = argparse.ArgumentParser(description="Construct question bank from BLEnD dataset")
    parser.add_argument(
        "--output", 
        type=str, 
        default=str(RAW_DATA_DIR / "preliminary_question_bank.json"),
        help="Path to save the output JSON"
    )
    args = parser.parse_args()
    
    ensure_dirs()
    construct_question_bank(Path(args.output))


if __name__ == "__main__":
    main()
