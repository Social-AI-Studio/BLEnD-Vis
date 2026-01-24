#!/usr/bin/env python3
"""
Score Evaluation Results

This script scores model outputs by extracting answer choices and comparing
to ground truth. It handles various output formats from different models.

Usage:
    python evaluation/score_results.py \
        --input results/my_model_vqa_results.json \
        --output results/my_model_vqa_score.json
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RESULTS_DIR, ensure_dirs


def extract_answer_choice(output: str) -> Optional[str]:
    """
    Extract the answer choice (A, B, C, D, etc.) from model output.
    
    This function handles various output formats:
    - Direct single letter: "A", "B", etc.
    - With parentheses: "(A)", "[A]"
    - With period: "A."
    - With explanation: "A. Because...", "The answer is A"
    - At end of explanation: "...therefore the answer is B"
    
    Args:
        output: Raw model output string
        
    Returns:
        Single uppercase letter or None if not found
    """
    if not output or not isinstance(output, str):
        return None
    
    text = output.strip()
    
    # Pattern 1: Direct single letter at start
    if len(text) == 1 and text.upper() in 'ABCDEFGH':
        return text.upper()
    
    # Pattern 2: Letter with punctuation at start (A., A), A:, [A], (A))
    match = re.match(r'^[\[\(]?([A-Ha-h])[\]\)\.:\s,]', text)
    if match:
        return match.group(1).upper()
    
    # Pattern 3: "Answer: X" or "The answer is X" patterns
    patterns = [
        r'(?:the\s+)?answer\s+is[\s:]+[\[\(]?([A-Ha-h])[\]\)]?',
        r'(?:correct\s+)?answer[\s:]+[\[\(]?([A-Ha-h])[\]\)]?',
        r'I\s+(?:would\s+)?(?:choose|select|pick)[\s:]+[\[\(]?([A-Ha-h])[\]\)]?',
        r'(?:option|choice)[\s:]+[\[\(]?([A-Ha-h])[\]\)]?',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    
    # Pattern 4: Letter in parentheses anywhere
    match = re.search(r'\(([A-Ha-h])\)', text)
    if match:
        return match.group(1).upper()
    
    # Pattern 5: Bold letter (markdown format)
    match = re.search(r'\*\*([A-Ha-h])\*\*', text)
    if match:
        return match.group(1).upper()
    
    # Pattern 6: First letter if it's A-H followed by space or punctuation
    match = re.match(r'^([A-Ha-h])(?:\s|[\.:\)\],])', text)
    if match:
        return match.group(1).upper()
    
    # Pattern 7: Last resort - any isolated letter A-D
    matches = re.findall(r'\b([A-Da-d])\b', text)
    if len(matches) == 1:
        return matches[0].upper()
    
    return None


def score_result(result: dict) -> dict:
    """
    Score a single result by comparing extracted answer to ground truth.
    
    Args:
        result: Dictionary with 'output' and 'answer_idx' keys
        
    Returns:
        Updated dictionary with 'extracted', 'correct' keys added
    """
    output = result.get("output", "")
    answer_idx = result.get("answer_idx", "")
    
    extracted = extract_answer_choice(output)
    correct = (extracted == answer_idx) if extracted and answer_idx else False
    
    return {
        **result,
        "extracted": extracted,
        "correct": correct
    }


def calculate_accuracy(scored_results: list) -> dict:
    """Calculate accuracy metrics from scored results."""
    total = len(scored_results)
    if total == 0:
        return {"total": 0, "correct": 0, "accuracy": 0.0, "extraction_rate": 0.0}
    
    correct = sum(1 for r in scored_results if r.get("correct", False))
    extracted = sum(1 for r in scored_results if r.get("extracted") is not None)
    
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total * 100, 2),
        "extracted": extracted,
        "extraction_rate": round(extracted / total * 100, 2)
    }


def main():
    parser = argparse.ArgumentParser(description="Score VLM evaluation results")
    parser.add_argument("--input", type=str, required=True, help="Input results JSON")
    parser.add_argument("--output", type=str, required=True, help="Output scored JSON")
    parser.add_argument("--verbose", action="store_true", help="Print detailed stats")
    args = parser.parse_args()
    
    ensure_dirs()
    
    # Load results
    print(f"Loading results from {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        results = json.load(f)
    print(f"Loaded {len(results)} results")
    
    # Score each result
    scored_results = []
    for result in results:
        scored = score_result(result)
        scored_results.append(scored)
    
    # Calculate metrics
    metrics = calculate_accuracy(scored_results)
    
    print(f"\n=== Scoring Summary ===")
    print(f"Total: {metrics['total']}")
    print(f"Extracted: {metrics['extracted']} ({metrics['extraction_rate']}%)")
    print(f"Correct: {metrics['correct']} ({metrics['accuracy']}%)")
    
    if args.verbose:
        # Show extraction failures
        failed = [r for r in scored_results if r.get("extracted") is None]
        if failed:
            print(f"\n=== Extraction Failures ({len(failed)}) ===")
            for r in failed[:5]:
                print(f"  MCQID: {r.get('MCQID')}")
                print(f"  Output: {r.get('output', '')[:100]}...")
                print()
    
    # Save scored results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(scored_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved scored results to {output_path}")
    
    # Also save summary metrics
    metrics_path = output_path.with_suffix('.metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
