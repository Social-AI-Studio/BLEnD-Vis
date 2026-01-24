#!/usr/bin/env python3
"""
Step 6: Train/Test Split

This script performs a stratified train/test split on the MCQ dataset.
Stratification is by topic to ensure balanced distribution across splits.
The split happens at the template ID level to prevent data leakage.

Usage:
    python scripts/06_train_test_split.py \
        --input data/processed/generated_mcqs_with_images.json \
        --output data/processed/generated_mcqs_split.json \
        --test_ratio 0.2 \
        --seed 42
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PROCESSED_DATA_DIR, LOGS_DIR, ensure_dirs, DEFAULT_RANDOM_SEED


def load_mcqs(input_path: Path) -> list:
    """Load MCQ dataset from JSON file."""
    print(f"Loading MCQ dataset from {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        mcqs = json.load(f)
    
    if not isinstance(mcqs, list):
        raise ValueError(f"Expected JSON to contain a list, got {type(mcqs)}")
    
    print(f"Loaded {len(mcqs)} MCQ instances")
    return mcqs


def group_by_template(mcqs: list) -> tuple:
    """
    Group MCQs by template ID and extract topics.
    
    Returns:
        Tuple of (mcqs_by_id dict, id_to_topic dict)
    """
    mcqs_by_id = {}
    id_to_topic = {}
    
    for mcq in mcqs:
        template_id = mcq.get("ID")
        topic = mcq.get("topic", "Unknown")
        
        if not template_id:
            print(f"Warning: MCQ without ID: {mcq.get('MCQID', 'N/A')}")
            continue
        
        if template_id not in mcqs_by_id:
            mcqs_by_id[template_id] = []
            id_to_topic[template_id] = topic
        elif id_to_topic[template_id] != topic:
            # Keep first topic if inconsistent
            pass
        
        mcqs_by_id[template_id].append(mcq)
    
    return mcqs_by_id, id_to_topic


def stratified_split(
    unique_ids: list,
    id_to_topic: dict,
    test_ratio: float,
    seed: int
) -> tuple:
    """
    Perform stratified split on template IDs by topic.
    
    Returns:
        Tuple of (train_ids, test_ids)
    """
    topics = [id_to_topic[tid] for tid in unique_ids]
    
    try:
        train_ids, test_ids, _, _ = train_test_split(
            unique_ids,
            topics,
            test_size=test_ratio,
            random_state=seed,
            stratify=topics
        )
        return train_ids, test_ids
    except ValueError as e:
        print(f"Stratification failed: {e}")
        print("Falling back to random split without stratification")
        train_ids, test_ids = train_test_split(
            unique_ids,
            test_size=test_ratio,
            random_state=seed
        )
        return train_ids, test_ids


def calculate_stats(
    all_mcqs: list,
    train_mcqs: list,
    test_mcqs: list
) -> pd.DataFrame:
    """Calculate topic distribution statistics."""
    train_topics = Counter([m.get('topic', 'Unknown') for m in train_mcqs])
    test_topics = Counter([m.get('topic', 'Unknown') for m in test_mcqs])
    total_topics = Counter([m.get('topic', 'Unknown') for m in all_mcqs])
    
    total = len(all_mcqs)
    train_total = len(train_mcqs)
    test_total = len(test_mcqs)
    
    stats = []
    for topic in sorted(total_topics.keys()):
        tc = total_topics.get(topic, 0)
        trc = train_topics.get(topic, 0)
        tec = test_topics.get(topic, 0)
        
        stats.append({
            "Topic": topic,
            "Total": tc,
            "Total%": f"{tc/total*100:.1f}%" if total > 0 else "0%",
            "Train": trc,
            "Train%": f"{trc/train_total*100:.1f}%" if train_total > 0 else "0%",
            "Test": tec,
            "Test%": f"{tec/test_total*100:.1f}%" if test_total > 0 else "0%",
        })
    
    # Add totals row
    stats.append({
        "Topic": "TOTAL",
        "Total": total,
        "Total%": "100%",
        "Train": train_total,
        "Train%": "100%",
        "Test": test_total,
        "Test%": "100%",
    })
    
    return pd.DataFrame(stats)


def main():
    parser = argparse.ArgumentParser(description="Stratified train/test split for MCQs")
    parser.add_argument("--input", type=str, required=True, help="Input MCQ JSON")
    parser.add_argument("--output", type=str, required=True, help="Output split JSON")
    parser.add_argument("--stats_file", type=str, default=str(LOGS_DIR / "train_test_split_stats.csv"))
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Fraction for test set")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()
    
    ensure_dirs()
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Load MCQs
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Error: Input file not found: {input_path}")
        return 1
    
    all_mcqs = load_mcqs(input_path)
    if not all_mcqs:
        print("Error: Empty MCQ list")
        return 1
    
    # Group by template ID
    print("\nGrouping MCQs by template ID...")
    mcqs_by_id, id_to_topic = group_by_template(all_mcqs)
    unique_ids = list(id_to_topic.keys())
    print(f"Found {len(unique_ids)} unique template IDs")
    
    # Stratified split
    print(f"\nPerforming stratified split (test_ratio={args.test_ratio})...")
    train_ids, test_ids = stratified_split(
        unique_ids, id_to_topic, args.test_ratio, args.seed
    )
    print(f"Train templates: {len(train_ids)}")
    print(f"Test templates: {len(test_ids)}")
    
    # Build train/test MCQ lists
    print("\nBuilding train/test MCQ lists...")
    train_mcqs = []
    for tid in tqdm(train_ids, desc="Building train set"):
        train_mcqs.extend(mcqs_by_id.get(tid, []))
    
    test_mcqs = []
    for tid in tqdm(test_ids, desc="Building test set"):
        test_mcqs.extend(mcqs_by_id.get(tid, []))
    
    print(f"\nTrain MCQs: {len(train_mcqs)}")
    print(f"Test MCQs: {len(test_mcqs)}")
    
    # Calculate and save stats
    print("\nCalculating statistics...")
    stats_df = calculate_stats(all_mcqs, train_mcqs, test_mcqs)
    print("\n--- Topic Distribution ---")
    print(stats_df.to_markdown(index=False))
    
    stats_path = Path(args.stats_file)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"\nStats saved to {stats_path}")
    
    # Save split dataset
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_data = {
        "train": train_mcqs,
        "test": test_mcqs
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"Split dataset saved to {output_path}")
    
    return 0


if __name__ == "__main__":
    exit(main())
