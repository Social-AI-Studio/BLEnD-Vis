#!/usr/bin/env python3
"""
Analyze Evaluation Results

This script analyzes scored evaluation results and generates summary tables
and visualizations. It supports multiple models, task types, and regions.

Usage:
    python analysis/analyze_results.py \
        --results_dir results/ \
        --mcq_file data/processed/generated_mcqs_split.json \
        --output_dir figures/
        
Example with specific models:
    python analysis/analyze_results.py \
        --results_dir results/ \
        --mcq_file data/processed/generated_mcqs_split.json \
        --models "GPT-4o,Qwen2.5-VL-7B,LLaVA-1.6-7B"
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    RESULTS_DIR, FIGURES_DIR, PROCESSED_DATA_DIR, ensure_dirs,
    REGION_CODES, REGION_CODES_REVERSED, MODEL_NAME_MAPPING
)


# Visualization configuration
MODEL_FAMILIES = {
    'DeepSeek': ['DeepSeek-VL2-small-2.8B', 'DeepSeek-VL2-tiny-1B'],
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

FAMILY_COLORS = {
    'DeepSeek': 'tab:blue', 'Qwen': 'tab:orange', 'LLaVA': 'tab:green',
    'Llama': 'tab:red', 'InternVL': 'tab:purple', 'Molmo': 'tab:brown',
    'NVILA': 'tab:pink', 'PaliGemma': 'tab:cyan', 'Kimi': 'tab:olive',
    'GPT': 'tab:gray'
}


def load_mcq_metadata(mcq_file: Path) -> pd.DataFrame:
    """Load MCQ metadata with splits."""
    with open(mcq_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        train_mcqs = data.get('train', [])
        test_mcqs = data.get('test', [])
        
        for mcq in train_mcqs:
            mcq['split'] = 'train'
        for mcq in test_mcqs:
            mcq['split'] = 'test'
        
        all_mcqs = train_mcqs + test_mcqs
    else:
        all_mcqs = data
        for mcq in all_mcqs:
            mcq['split'] = mcq.get('split', 'unknown')
    
    return pd.DataFrame(all_mcqs)


def load_results(results_dir: Path) -> pd.DataFrame:
    """Load all scored result files from directory."""
    all_scores = []
    
    for file_path in tqdm(list(results_dir.glob("*_score.json")), desc="Loading results"):
        try:
            # Infer task type from filename
            fname = file_path.stem.replace('_score', '')
            
            if 'vqa' in fname.lower() or 'image' in fname.lower():
                task_type = 'VQA'
            elif 'rephrased' in fname.lower():
                task_type = 'Rephrased'
            else:
                task_type = 'Original'
            
            # Infer model name
            model_name = None
            for key, name in MODEL_NAME_MAPPING.items():
                if key in fname.lower():
                    model_name = name
                    break
            
            if not model_name:
                model_name = fname.split('_')[0]  # Fallback
            
            with open(file_path, 'r', encoding='utf-8') as f:
                scores = json.load(f)
            
            for score in scores:
                score['model'] = model_name
                score['task_type'] = task_type
                score['source_file'] = file_path.name
            
            all_scores.extend(scores)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return pd.DataFrame(all_scores)


def merge_results_with_metadata(
    df_results: pd.DataFrame,
    df_metadata: pd.DataFrame
) -> pd.DataFrame:
    """Merge results with MCQ metadata."""
    df_merged = pd.merge(
        df_results,
        df_metadata[['MCQID', 'country', 'topic', 'split']],
        on='MCQID',
        how='left'
    )
    df_merged['correct'] = df_merged['correct'].astype(bool)
    return df_merged


def analyze_by_group(
    df: pd.DataFrame,
    group_cols: List[str]
) -> pd.DataFrame:
    """Calculate accuracy by grouping columns."""
    agg = df.groupby(group_cols)['correct'].agg(
        Accuracy=lambda x: x.mean() * 100,
        Count='count'
    ).reset_index()
    agg['Accuracy'] = agg['Accuracy'].round(2)
    return agg


def generate_model_task_table(df: pd.DataFrame) -> pd.DataFrame:
    """Generate model x task accuracy table."""
    agg = analyze_by_group(df, ['model', 'task_type'])
    
    pivot = agg.pivot_table(
        index='model',
        columns='task_type',
        values='Accuracy'
    ).reset_index()
    
    # Calculate mean across tasks
    task_cols = [c for c in pivot.columns if c != 'model']
    if task_cols:
        pivot['Mean'] = pivot[task_cols].mean(axis=1).round(2)
    
    pivot = pivot.sort_values('Mean', ascending=False)
    
    # Add overall mean row
    mean_row = {'model': '**Mean (Overall)**'}
    for col in pivot.columns:
        if col != 'model':
            mean_row[col] = pivot[col].mean().round(2)
    pivot = pd.concat([pivot, pd.DataFrame([mean_row])], ignore_index=True)
    
    return pivot


def generate_region_table(df: pd.DataFrame, task_type: str) -> pd.DataFrame:
    """Generate region x model accuracy table for specific task."""
    df_task = df[df['task_type'] == task_type]
    
    agg = analyze_by_group(df_task, ['country', 'model'])
    
    pivot = agg.pivot_table(
        index='country',
        columns='model',
        values='Accuracy'
    )
    
    # Map country names to codes
    pivot.index = [REGION_CODES_REVERSED.get(idx, idx[:2]) for idx in pivot.index]
    
    # Add mean column
    pivot['Mean'] = pivot.mean(axis=1).round(2)
    pivot = pivot.sort_values('Mean', ascending=False)
    
    # Add mean row
    mean_row = pivot.mean().round(2)
    pivot.loc['**Mean**'] = mean_row
    
    return pivot


def generate_topic_table(df: pd.DataFrame) -> pd.DataFrame:
    """Generate topic accuracy breakdown."""
    agg = analyze_by_group(df, ['topic', 'task_type'])
    
    pivot = agg.pivot_table(
        index='topic',
        columns='task_type',
        values='Accuracy'
    ).reset_index()
    
    task_cols = [c for c in pivot.columns if c != 'topic']
    if task_cols:
        pivot['Mean'] = pivot[task_cols].mean(axis=1).round(2)
    
    pivot = pivot.sort_values('Mean', ascending=False)
    return pivot


def get_model_palette(models: List[str]) -> List:
    """Generate color palette based on model families."""
    palette = []
    
    for model in models:
        color = None
        for family, family_models in MODEL_FAMILIES.items():
            if model in family_models:
                color = FAMILY_COLORS.get(family, 'gray')
                break
        palette.append(color or 'gray')
    
    return palette


def plot_region_performance(
    df: pd.DataFrame,
    task_type: str,
    output_path: Optional[Path] = None
):
    """Create bar plot of model performance by region."""
    df_task = df[df['task_type'] == task_type]
    
    agg = analyze_by_group(df_task, ['country', 'model'])
    
    pivot = agg.pivot_table(
        index='country',
        columns='model',
        values='Accuracy'
    )
    
    # Map to region codes
    pivot.index = [REGION_CODES_REVERSED.get(idx, idx[:2]) for idx in pivot.index]
    pivot['Mean'] = pivot.mean(axis=1)
    pivot = pivot.sort_values('Mean', ascending=False).drop(columns='Mean')
    
    if pivot.empty:
        print(f"No data to plot for {task_type}")
        return
    
    # Create plot
    models = pivot.columns.tolist()
    palette = get_model_palette(models)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 5))
    
    pivot.plot(kind='bar', ax=ax, width=0.85, color=palette)
    
    ax.set_title(f'Model Performance: {task_type} by Region', fontsize=16)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_xlabel('')
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(len(models), 5),
        fontsize=10
    )
    ax.tick_params(axis='x', rotation=0, labelsize=11)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        print(f"Saved plot to {output_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Analyze BLEnD-VIS evaluation results")
    parser.add_argument("--results_dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--mcq_file", type=str, 
                        default=str(PROCESSED_DATA_DIR / "generated_mcqs_split.json"))
    parser.add_argument("--output_dir", type=str, default=str(FIGURES_DIR))
    parser.add_argument("--split", type=str, choices=["train", "test", "all"],
                        default="test", help="Which split to analyze")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated list of models to include")
    parser.add_argument("--save_tables", action="store_true",
                        help="Save tables to CSV files")
    args = parser.parse_args()
    
    ensure_dirs()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading MCQ metadata...")
    df_metadata = load_mcq_metadata(Path(args.mcq_file))
    print(f"Loaded {len(df_metadata)} MCQ instances")
    
    print("\nLoading results...")
    df_results = load_results(results_dir)
    
    if df_results.empty:
        print("No results found!")
        return
    
    print(f"Loaded {len(df_results)} result entries")
    
    # Merge
    df = merge_results_with_metadata(df_results, df_metadata)
    
    # Filter by split
    if args.split != "all":
        df = df[df['split'] == args.split]
        print(f"Filtered to {args.split} split: {len(df)} entries")
    
    # Filter by models if specified
    if args.models:
        model_list = [m.strip() for m in args.models.split(',')]
        df = df[df['model'].isin(model_list)]
        print(f"Filtered to specified models: {len(df)} entries")
    
    # Generate tables
    print("\n" + "="*60)
    print("MODEL × TASK ACCURACY TABLE")
    print("="*60)
    model_task_table = generate_model_task_table(df)
    print(model_task_table.to_markdown(index=False))
    
    if args.save_tables:
        model_task_table.to_csv(output_dir / "model_task_accuracy.csv", index=False)
    
    # Region tables for each task
    for task in df['task_type'].unique():
        print(f"\n" + "="*60)
        print(f"REGION ACCURACY: {task}")
        print("="*60)
        region_table = generate_region_table(df, task)
        print(region_table.round(2).to_markdown())
        
        if args.save_tables:
            region_table.to_csv(output_dir / f"region_accuracy_{task.lower()}.csv")
    
    # Topic table
    print("\n" + "="*60)
    print("TOPIC ACCURACY TABLE")
    print("="*60)
    topic_table = generate_topic_table(df)
    print(topic_table.to_markdown(index=False))
    
    if args.save_tables:
        topic_table.to_csv(output_dir / "topic_accuracy.csv", index=False)
    
    # Generate plots
    for task in df['task_type'].unique():
        plot_path = output_dir / f"region_performance_{task.lower()}.png"
        plot_region_performance(df, task, plot_path)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
