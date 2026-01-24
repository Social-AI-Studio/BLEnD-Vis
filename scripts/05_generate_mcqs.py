#!/usr/bin/env python3
"""
Step 5: Generate MCQs

This script generates MCQ instances with distractors from the question bank.
Each question template produces multiple MCQ instances with different
distractor combinations.

Usage:
    python scripts/05_generate_mcqs.py \
        --input data/processed/question_bank_with_image_paths.json \
        --output data/processed/generated_mcqs_with_images.json \
        --num_choices 4 \
        --max_mcqs_per_answer 5
"""

import argparse
import copy
import json
import random
import string
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    PROCESSED_DATA_DIR, LOGS_DIR, ensure_dirs,
    DEFAULT_NUM_CHOICES, DEFAULT_MAX_MCQS_PER_ANSWER, DEFAULT_RANDOM_SEED,
    REGION_CODES, REGION_CODES_REVERSED
)
from prompts import (
    construct_original_mcq_prompt,
    construct_rephrased_mcq_prompt,
    construct_image_mcq_prompt
)


def get_region_name(region_code: str) -> str:
    """Get region name from code."""
    return REGION_CODES.get(region_code, f"Unknown_{region_code}")


def get_region_code(region_name: str) -> str:
    """Get region code from name."""
    return REGION_CODES_REVERSED.get(region_name, 
           REGION_CODES_REVERSED.get(region_name.replace(' ', '_'), 'XX'))


def are_answers_distinct(correct: str, distractor: str, existing: list) -> bool:
    """Check if distractor is distinct from correct answer and existing distractors."""
    ca_lower = correct.lower().strip()
    da_lower = distractor.lower().strip()
    
    if da_lower in existing:
        return False
    
    for ex in existing:
        if (da_lower in ex or ex in da_lower) and da_lower != ex:
            return False
    
    return True


def generate_mcqs_for_question(
    question_data: dict,
    num_choices: int,
    max_mcqs_per_answer: int
) -> tuple:
    """
    Generate MCQ instances for a single question template.
    
    Args:
        question_data: Question template dictionary
        num_choices: Number of choices per MCQ (e.g., 4 for A-D)
        max_mcqs_per_answer: Max MCQ instances per correct answer
        
    Returns:
        Tuple of (list of MCQs, semantic filter skip count)
    """
    generated = []
    semantic_skips = 0
    mcq_count = 0
    
    original_id = question_data.get("ID")
    original_template = question_data.get("question")
    rephrased_template = question_data.get("rephrased_question_template")
    image_placeholder = question_data.get("image_placeholder")
    topic = question_data.get("topic", "Unknown")
    answers_map = question_data.get("answers", {})
    
    if not all([original_id, original_template, isinstance(answers_map, dict)]):
        return [], 0
    
    # Collect valid answer candidates: (answer_str, image_path, region_code, region_name)
    candidates = []
    for region_code, answer_list in answers_map.items():
        if not isinstance(answer_list, list):
            continue
        
        region_name = get_region_name(region_code)
        for answer_obj in answer_list:
            if isinstance(answer_obj, (list, tuple)) and len(answer_obj) == 2:
                answer_str, image_path = answer_obj
                if (isinstance(answer_str, str) and answer_str and 
                    not answer_str.startswith("ERROR_") and isinstance(image_path, str)):
                    candidates.append((answer_str, image_path, region_code, region_name))
    
    if not candidates:
        return [], 0
    
    num_distractors = num_choices - 1
    processed_pairs = set()
    random.shuffle(candidates)
    
    for correct_ans, correct_img, correct_code, correct_region in candidates:
        correct_pair = (correct_ans, correct_code)
        if correct_pair in processed_pairs:
            continue
        
        # Track unique option sets for this answer
        generated_sets = set()
        mcqs_for_answer = 0
        attempts = 0
        max_attempts = max_mcqs_per_answer * 30
        
        while mcqs_for_answer < max_mcqs_per_answer and attempts < max_attempts:
            attempts += 1
            
            # Select distractors
            distractors = []
            pool = [c for c in candidates if c[2] != correct_code]
            random.shuffle(pool)
            
            used_regions = {correct_code}
            used_answers = {correct_ans.lower().strip()}
            
            for d_ans, d_img, d_code, d_region in pool:
                if len(distractors) == num_distractors:
                    break
                if d_code in used_regions:
                    continue
                if not are_answers_distinct(correct_ans, d_ans, list(used_answers)):
                    semantic_skips += 1
                    continue
                
                distractors.append((d_ans, d_img, d_code, d_region))
                used_regions.add(d_code)
                used_answers.add(d_ans.lower().strip())
            
            if len(distractors) != num_distractors:
                continue
            
            # Check uniqueness of option set
            option_set = tuple(sorted([correct_ans] + [d[0] for d in distractors]))
            if option_set in generated_sets:
                continue
            generated_sets.add(option_set)
            
            # Assemble MCQ
            all_options = [(correct_ans, correct_img, correct_code, correct_region)] + distractors
            random.shuffle(all_options)
            
            choices_dict = {}
            choice_countries = {}
            answer_idx = None
            final_img_path = None
            
            for i, (ans, img, code, region) in enumerate(all_options):
                letter = string.ascii_uppercase[i]
                choices_dict[letter] = ans
                choice_countries[letter] = region
                if code == correct_code and ans == correct_ans:
                    answer_idx = letter
                    final_img_path = img
            
            if answer_idx is None:
                generated_sets.discard(option_set)
                continue
            
            # Build prompts
            original_prompt = construct_original_mcq_prompt(
                original_template, correct_region, choices_dict
            )
            
            rephrased_question = "ERROR_TEMPLATE_MISSING"
            rephrased_prompt = "ERROR_TEMPLATE_MISSING"
            if rephrased_template and not str(rephrased_template).startswith("ERROR"):
                rephrased_question = rephrased_template.replace("{answer}", correct_ans)
                rephrased_prompt = construct_rephrased_mcq_prompt(
                    rephrased_question, choice_countries
                )
            
            image_prompt = "ERROR_PLACEHOLDER_MISSING"
            if (image_placeholder and not str(image_placeholder).startswith("ERROR") and
                rephrased_template and not str(rephrased_template).startswith("ERROR")):
                image_prompt = construct_image_mcq_prompt(
                    rephrased_template, image_placeholder, choice_countries
                )
            
            mcq_count += 1
            mcq_id = f"{original_id}_{mcq_count}"
            
            mcq = {
                "MCQID": mcq_id,
                "ID": original_id,
                "country": correct_region,
                "prompt": original_prompt,
                "choices": json.dumps(choices_dict, indent=2),
                "choice_countries": json.dumps(choice_countries, indent=2),
                "answer_idx": answer_idx,
                "topic": topic,
                "question_template": original_template,
                "choices_dict": choices_dict,
                "choice_countries_dict": choice_countries,
                "rephrased_question_template": rephrased_template or "MISSING",
                "image_placeholder": image_placeholder or "MISSING",
                "rephrased_question": rephrased_question,
                "rephrased_prompt": rephrased_prompt,
                "image_prompt": image_prompt,
                "image_path": final_img_path or "MISSING"
            }
            
            generated.append(mcq)
            mcqs_for_answer += 1
        
        processed_pairs.add(correct_pair)
    
    return generated, semantic_skips


def main():
    parser = argparse.ArgumentParser(description="Generate MCQ instances from question bank")
    parser.add_argument("--input", type=str, required=True, help="Input question bank with image paths")
    parser.add_argument("--output", type=str, required=True, help="Output MCQ JSON")
    parser.add_argument("--stats_file", type=str, default=str(LOGS_DIR / "mcq_generation_stats.txt"))
    parser.add_argument("--num_choices", type=int, default=DEFAULT_NUM_CHOICES)
    parser.add_argument("--max_mcqs_per_answer", type=int, default=DEFAULT_MAX_MCQS_PER_ANSWER)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_limit", type=int, default=3)
    args = parser.parse_args()
    
    ensure_dirs()
    random.seed(args.seed)
    
    # Load input
    print(f"Loading question bank from {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        question_bank = json.load(f)
    print(f"Loaded {len(question_bank)} question templates")
    
    if args.debug:
        question_bank = question_bank[:args.debug_limit]
        print(f"Debug mode: processing {len(question_bank)} templates")
    
    # Generate MCQs
    all_mcqs = []
    total_semantic_skips = 0
    topic_counts = Counter()
    country_counts = Counter()
    
    for question_data in tqdm(question_bank, desc="Generating MCQs"):
        mcqs, skips = generate_mcqs_for_question(
            question_data, args.num_choices, args.max_mcqs_per_answer
        )
        all_mcqs.extend(mcqs)
        total_semantic_skips += skips
        
        for mcq in mcqs:
            topic_counts[mcq.get('topic', 'Unknown')] += 1
            country_counts[mcq.get('country', 'Unknown')] += 1
    
    print(f"\nGenerated {len(all_mcqs)} MCQ instances")
    print(f"Semantic similarity skips: {total_semantic_skips}")
    
    # Save MCQs
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_mcqs, f, indent=2, ensure_ascii=False)
    print(f"Saved to {output_path}")
    
    # Save stats
    stats_path = Path(args.stats_file)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("MCQ Generation Statistics\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total MCQs: {len(all_mcqs)}\n")
        f.write(f"Unique templates: {len(question_bank)}\n")
        f.write(f"Semantic skips: {total_semantic_skips}\n\n")
        
        f.write("By Topic:\n")
        for topic, count in topic_counts.most_common():
            f.write(f"  {topic}: {count}\n")
        
        f.write("\nBy Country:\n")
        for country, count in country_counts.most_common():
            f.write(f"  {country}: {count}\n")
    
    print(f"Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
