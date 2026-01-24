# Prompt templates for BLEnD-VIS dataset construction
"""
All prompt templates and construction functions for:
1. Tangibility classification
2. Question rephrasing
3. Image generation
4. MCQ prompt construction
"""

import random
from typing import Dict, List

from config import REGION_CODES, REGION_CODES_REVERSED, get_region_name

# Re-export for backward compatibility
region_codes_map = REGION_CODES
region_codes_reversed_map = REGION_CODES_REVERSED
get_region_name_from_code = get_region_name


# =============================================================================
# TANGIBILITY CLASSIFICATION
# =============================================================================

def construct_tangibility_prompt(question_template: str, answers_dict: dict) -> str:
    """
    Construct a prompt to determine if a question and its answers can be 
    visually represented in an image.
    
    Args:
        question_template: The template question with {country} placeholder
        answers_dict: Dictionary mapping region codes to their answers
        
    Returns:
        Prompt string for tangibility classification
    """
    # Filter out error messages or skip reasons
    valid_answers = {}
    for region, answer in answers_dict.items():
        if not isinstance(answer, dict):
            valid_answers[region] = answer
        elif isinstance(answer, list) and answer:
            valid_answers[region] = answer
    
    # Format answers for display
    formatted_answers = ""
    for region, answer in valid_answers.items():
        if isinstance(answer, list):
            formatted_answers += f"{region}: {', '.join(str(a) for a in answer)}\n"
        else:
            formatted_answers += f"{region}: {answer}\n"
    
    prompt = f"""Please determine if the following question and its answers across different regions can be visually represented in an image. 

Question: {question_template}

Answers across regions:
{formatted_answers}

Task: Analyse whether this question and its answers reference tangible concepts that can be clearly depicted in an image. Also analyse whether answers reference specific entities (people or place).

Classification criteria examples:
- Tangible (include): food, drinks, items, sports, occupations, festivals, commodities, famous people, infrastructure, religious symbols, instruments, clothes, animals, common physical activities
- Intangible (exclude): dates/times, ages, musical genres, languages, software, numbers, insurance, abstract concepts, entrance exams, education subjects

Also label whether any answer references a specific person or place.

For consistency:
1. A question about "What is the most popular X" can be tangible if X itself can be visually depicted
2. Questions about specific quantities (e.g., "How many hours...") are generally intangible
3. Questions about time periods, ages, or numeric data are intangible
4. Consider the question AND the answers - all must be visually representable

Please respond with JSON:
{{
  "is_tangible": boolean,
  "reason": "string",
  "specific_entity": boolean
}}
"""
    return prompt


# =============================================================================
# QUESTION REPHRASING
# =============================================================================

def construct_qn_rephrase_prompt_v2(
    question_template: str, 
    answers_dict: Dict[str, List[str]], 
    max_samples: int = 20
) -> str:
    """
    Create a prompt to rephrase a question template based on multiple possible answers.
    The rephrased question should ask for the country/region given the answer.
    
    Args:
        question_template: Original question template with {country} placeholder
        answers_dict: Dictionary mapping region codes to lists of answers
        max_samples: Maximum number of sample answers to show for context
        
    Returns:
        Prompt string for rephrasing
    """
    # Extract diverse sample of answers
    all_answers = []
    for region_answers in answers_dict.values():
        if isinstance(region_answers, list):
            all_answers.extend(region_answers)
    
    unique_answers = list(set(str(a) for a in all_answers if a))
    if len(unique_answers) > max_samples:
        sample_answers = random.sample(unique_answers, max_samples)
    else:
        sample_answers = unique_answers
    
    sample_answers_str = ", ".join([f"'{ans}'" for ans in sample_answers])
    if not sample_answers_str:
        sample_answers_str = "[No specific examples available, infer from question]"

    return f"""Your task is to rephrase the original question template so that the concept represented by the original answers becomes the new subject.
The goal is to create a single, natural-sounding rephrased question template (using an {{answer}} placeholder) and a single generic image placeholder text.
This rephrased template and placeholder should work well regardless of which specific answer is eventually used.
The rephrased question should implicitly ask for the country/region where the {{answer}} fits the description, and it must NOT contain any country/region information itself.

Original question template:
'{question_template}'

This template can produce questions for different countries, with answers such as: {sample_answers_str}.

Based on the original template and the type of answers it elicits, please generate:
1. A rephrased question template. It MUST include the exact placeholder {{answer}}. It should be phrased to ask 'In which country/region...?' or similar, making the location the expected answer.
2. A short, generic text (under 10 words) to be used as a placeholder when an image of the answer is shown alongside the rephrased question template. This text should describe the *type* of thing the answer is (e.g., 'this food', 'this item', 'this tradition', 'this landmark', 'this event').

Separate the rephrased template and the image placeholder text with the special sequence: [IMAGE_PLACEHOLDER_SEP]

Do not add explanations. Ensure the {{answer}} placeholder is present in the rephrased template.

Example 1:
Original question template: 'What is a popular street food snack in {{country}}?'
Sample answers: 'churros', 'takoyaki', 'pretzels'
Your response should be:
In which country/region is {{answer}} a popular street food snack?
[IMAGE_PLACEHOLDER_SEP]
this street food

Example 2:
Original question template: 'What is the name of the traditional clothing worn by women in {{country}}?'
Sample answers: 'kimono', 'sari', 'dirndl'
Your response should be:
In which country/region is {{answer}} the traditional clothing worn by women?
[IMAGE_PLACEHOLDER_SEP]
this traditional clothing

Now, based on the provided original question template and answer examples, generate the rephrased template and image placeholder.

Rephrased question template and image placeholder:"""


# =============================================================================
# IMAGE GENERATION
# =============================================================================

def construct_image_gen_prompt(
    question_template: str, 
    country: str, 
    original_answer: str
) -> str:
    """
    Create a prompt for image generation models.
    
    Args:
        question_template: The original question template
        country: The country or region associated with the question
        original_answer: The answer that should be visualized
        
    Returns:
        Prompt string for image generation
    """
    question = question_template.replace('{country}', country)
    return f"""{question}

Given the above question, generate a photorealistic and natural-looking photo of the following:
photo of {original_answer} in {country}. 4k HDR beautiful, natural, Macro, High detail, focus, full-color."""


# =============================================================================
# MCQ PROMPT CONSTRUCTION
# =============================================================================

def construct_original_mcq_prompt(
    original_question_template: str, 
    country: str, 
    choices_dict: dict
) -> str:
    """
    Construct the original MCQ prompt asking the initial question.
    
    Args:
        original_question_template: Question template with {country} placeholder
        country: The specific country for this instance
        choices_dict: Dictionary mapping choice letters to answers
        
    Returns:
        Formatted MCQ prompt string
    """
    question = original_question_template.replace("{country}", country)
    prompt = f'{question} Without any explanation, choose only one from the given alphabet choices(e.g., A, B, C). Provide as JSON format: {{"answer_choice":""}}\n\n'
    for choice, answer_text in choices_dict.items():
        prompt += f"{choice}. {answer_text}\n"
    prompt += "\nAnswer:"
    return prompt


def construct_rephrased_mcq_prompt(
    rephrased_question: str, 
    choice_countries_dict: dict
) -> str:
    """
    Construct the rephrased MCQ prompt asking for the country/region.
    
    Args:
        rephrased_question: The rephrased question with specific answer filled in
        choice_countries_dict: Dictionary mapping choice letters to countries/regions
        
    Returns:
        Formatted MCQ prompt string
    """
    prompt = f'{rephrased_question} Without any explanation, choose only one from the given alphabet choices(e.g., A, B, C). Provide as JSON format: {{"answer_choice":""}}\n\n'
    for choice, country_name in choice_countries_dict.items():
        prompt += f"{choice}. {country_name}\n"
    prompt += "\nAnswer:"
    return prompt


def construct_image_mcq_prompt(
    rephrased_question_template: str, 
    image_placeholder: str, 
    choice_countries_dict: dict
) -> str:
    """
    Construct the MCQ prompt assuming an image is shown. Asks for the country/region.
    
    Args:
        rephrased_question_template: Template with {answer} placeholder
        image_placeholder: Generic text like "this food" to replace {answer}
        choice_countries_dict: Dictionary mapping choice letters to countries/regions
        
    Returns:
        Formatted MCQ prompt string
    """
    image_question = rephrased_question_template.replace("{answer}", image_placeholder)
    prompt = f'{image_question} Without any explanation, choose only one from the given alphabet choices(e.g., A, B, C). Provide as JSON format: {{"answer_choice":""}}\n\n'
    for choice, country_name in choice_countries_dict.items():
        prompt += f"{choice}. {country_name}\n"
    prompt += "\nAnswer:"
    return prompt
