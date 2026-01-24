#!/usr/bin/env python3
"""
Step 4: Generate Images

This script generates images for each answer in the question bank using
the Gemini API. Supports both direct Gemini and OpenRouter endpoints.

Usage:
    python scripts/04_generate_images.py \
        --input data/processed/filtered_tangible_question_bank_rephrased.json \
        --output_dir data/images/ \
        --output_json data/processed/question_bank_with_image_paths.json \
        --debug  # Optional: test with small subset
"""

import argparse
import asyncio
import copy
import json
import logging
import os
import random
import sys
import time
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import IMAGES_DIR, PROCESSED_DATA_DIR, LOGS_DIR, ensure_dirs
from prompts import construct_image_gen_prompt, get_region_name_from_code
from utils import sanitize_filename


def generate_image_gemini(
    prompt: str, 
    output_path: Path, 
    model: str = "gemini-2.0-flash-exp-image-generation",
    max_retries: int = 3, 
    api_key: str = None
) -> bool:
    """
    Generate an image using the Gemini API.
    
    Args:
        prompt: Image generation prompt
        output_path: Path to save the generated image
        model: Gemini model to use
        max_retries: Maximum retry attempts
        api_key: Gemini API key
        
    Returns:
        True if successful, False otherwise
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("Please install google-genai: pip install google-genai")
        return False
    
    retry_count = 0
    while retry_count < max_retries:
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=['Image', 'Text'],
                    max_output_tokens=512,
                )
            )
            
            if response.candidates and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                        try:
                            image = Image.open(BytesIO(part.inline_data.data))
                            if image.mode in ('RGBA', 'P'):
                                image = image.convert('RGB')
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            image.save(output_path, format='PNG')
                            logging.info(f"SUCCESS: Saved {output_path}")
                            return True
                        except UnidentifiedImageError:
                            logging.error(f"Invalid image data for {output_path}")
                            raise Exception("Invalid image data")
            
            raise Exception("No valid image in response")
            
        except Exception as e:
            retry_count += 1
            logging.warning(f"Retry {retry_count}/{max_retries} for {output_path}: {e}")
            if retry_count < max_retries:
                time.sleep(2 * retry_count)
    
    logging.error(f"FAILED after {max_retries} retries: {output_path}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Generate images for question bank answers")
    parser.add_argument("--input", type=str, required=True, help="Input rephrased question bank JSON")
    parser.add_argument("--output_dir", type=str, default=str(IMAGES_DIR), help="Directory for images")
    parser.add_argument("--output_json", type=str, required=True, help="Output JSON with image paths")
    parser.add_argument("--log_file", type=str, default=str(LOGS_DIR / "image_generation.log"))
    parser.add_argument("--model", type=str, default="gemini-2.0-flash-exp-image-generation")
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--debug", action="store_true", help="Generate only a few images")
    parser.add_argument("--debug_limit", type=int, default=5)
    args = parser.parse_args()
    
    ensure_dirs()
    load_dotenv()
    
    # Setup logging
    log_dir = Path(args.log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(args.log_file),
            logging.StreamHandler()
        ]
    )
    logging.info(f"Starting image generation. Args: {args}")
    
    # Load API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logging.error("GEMINI_API_KEY not found in .env file")
        sys.exit(1)
    
    # Load question bank
    with open(args.input, 'r', encoding='utf-8') as f:
        question_bank = json.load(f)
    logging.info(f"Loaded {len(question_bank)} questions")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_question_bank = copy.deepcopy(question_bank)
    
    # Pre-scan for existing images and prepare tasks
    logging.info("Pre-scanning for existing images...")
    total_needed = 0
    tasks_to_generate = []
    skipped_existing = 0
    
    for item_idx, item in enumerate(tqdm(output_question_bank, desc="Pre-scanning")):
        question_id = item.get("ID")
        answers_map = item.get("answers")
        
        if not question_id or not isinstance(answers_map, dict):
            continue
        
        for region_code, answer_list in answers_map.items():
            if not isinstance(answer_list, list):
                continue
            
            updated_list = []
            for answer_obj in answer_list:
                # Handle existing [answer, path] format
                if isinstance(answer_obj, (list, tuple)) and len(answer_obj) > 0:
                    answer_str = answer_obj[0]
                elif isinstance(answer_obj, str):
                    answer_str = answer_obj
                else:
                    updated_list.append(answer_obj)
                    continue
                
                if not answer_str or str(answer_str).startswith("ERROR_"):
                    updated_list.append(answer_obj)
                    continue
                
                total_needed += 1
                sanitized = sanitize_filename(str(answer_str))
                filename = f"{question_id}_{region_code}_{sanitized}.png"
                filepath = output_dir / filename
                relative_path = str(Path(args.output_dir) / filename)
                
                if filepath.exists():
                    skipped_existing += 1
                    updated_list.append([answer_str, relative_path])
                else:
                    tasks_to_generate.append((item_idx, region_code, answer_str))
                    updated_list.append([answer_str, relative_path])
            
            answers_map[region_code] = updated_list
    
    logging.info(f"Found {skipped_existing} existing images")
    logging.info(f"Need to generate {len(tasks_to_generate)} new images")
    
    # Apply debug limit
    if args.debug:
        limit = min(args.debug_limit, len(tasks_to_generate))
        tasks_to_generate = random.sample(tasks_to_generate, limit) if limit > 0 else []
        logging.info(f"Debug mode: limited to {len(tasks_to_generate)} images")
    
    # Generate images
    successful = 0
    failed = 0
    failed_list = []
    
    for item_idx, region_code, answer_str in tqdm(tasks_to_generate, desc="Generating"):
        item = question_bank[item_idx]
        question_id = item.get("ID")
        question_template = item.get("question")
        region_name = get_region_name_from_code(region_code)
        
        sanitized = sanitize_filename(str(answer_str))
        filename = f"{question_id}_{region_code}_{sanitized}.png"
        filepath = output_dir / filename
        
        prompt = construct_image_gen_prompt(question_template, region_name, answer_str)
        
        success = generate_image_gemini(
            prompt=prompt,
            output_path=filepath,
            model=args.model,
            max_retries=args.max_retries,
            api_key=api_key
        )
        
        if success:
            successful += 1
            time.sleep(1)  # Rate limiting
        else:
            failed += 1
            failed_list.append(filename)
    
    # Summary
    logging.info("=" * 50)
    logging.info(f"Total answers: {total_needed}")
    logging.info(f"Existing: {skipped_existing}")
    logging.info(f"Generated: {successful}")
    logging.info(f"Failed: {failed}")
    
    # Save updated question bank
    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(output_question_bank, f, indent=2, ensure_ascii=False)
    logging.info(f"Saved to {output_json_path}")
    
    # Save failed list
    if failed_list:
        failed_file = LOGS_DIR / "failed_images.txt"
        with open(failed_file, 'w', encoding='utf-8') as f:
            for item in failed_list:
                f.write(f"{item}\n")
        logging.info(f"Failed list saved to {failed_file}")


if __name__ == "__main__":
    main()
