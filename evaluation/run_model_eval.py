#!/usr/bin/env python3
"""
Unified Evaluation Runner for BLEnD-Vis

Supports multiple VLMs via a single CLI and standardized output format.
"""

import argparse
import base64
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import IMAGES_DIR, ensure_dirs


# ------------------------------
# Helpers
# ------------------------------

def load_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Support split files
        return data.get("train", []) + data.get("test", [])
    return data


def save_json(data: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def resolve_image_path(image_path: Optional[str], image_base_dir: Optional[str]) -> Optional[Path]:
    if not image_path:
        return None
    p = Path(image_path)
    if p.is_file():
        return p
    if image_base_dir:
        candidate = Path(image_base_dir) / image_path
        if candidate.is_file():
            return candidate
    # Try repo images dir
    candidate = IMAGES_DIR / image_path
    if candidate.is_file():
        return candidate
    return None


def encode_image_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def get_prompt(item: Dict[str, Any], task: str) -> str:
    if task == "original":
        return item.get("prompt", "")
    if task == "rephrased":
        return item.get("rephrased_prompt", "")
    if task == "vqa":
        return item.get("image_prompt", "")
    raise ValueError(f"Unknown task: {task}")


# ------------------------------
# Evaluators
# ------------------------------

@dataclass
class GenerationConfig:
    max_new_tokens: int = 100
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


class BaseEvaluator:
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, **kwargs):
        self.model_id = model_id
        self.gen_cfg = gen_cfg

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        raise NotImplementedError


class OpenRouterEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, api_key: str):
        super().__init__(model_id, gen_cfg)
        import requests
        self.requests = requests
        self.api_key = api_key
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not set")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        messages = [{"role": "user", "content": []}]
        if image_path:
            img_b64 = encode_image_base64(image_path)
            messages[0]["content"].append({"type": "image_url", "image_url": {"url": img_b64}})
        messages[0]["content"].append({"type": "text", "text": prompt})
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": self.gen_cfg.max_new_tokens,
            "temperature": self.gen_cfg.temperature,
            "top_p": self.gen_cfg.top_p,
        }
        resp = self.requests.post(self.api_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


class Qwen25VLEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device_map: str = "auto"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        try:
            from qwen_vl_utils import process_vision_info
            self.process_vision_info = process_vision_info
        except ModuleNotFoundError:
            self.process_vision_info = None
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map=device_map,
        )
        self.model.eval()

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        messages = [{"role": "user", "content": []}]
        if image_path:
            messages[0]["content"].append({"type": "image", "image": str(image_path)})
        messages[0]["content"].append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.process_vision_info:
            image_inputs, video_inputs = self.process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
        else:
            # Fallback: load images directly without qwen_vl_utils
            images = []
            if image_path:
                images = [Image.open(image_path).convert("RGB")]
            inputs = self.processor(
                text=[text],
                images=images if images else None,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.gen_cfg.max_new_tokens)
        trimmed = out[0][inputs.input_ids.shape[1]:]
        return self.processor.decode(trimmed, skip_special_tokens=True).strip()


class MolmoEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device: str = "cuda:0"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig as HFGenConfig
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        self.hf_gen_cfg = HFGenConfig(
            max_new_tokens=self.gen_cfg.max_new_tokens,
            do_sample=self.gen_cfg.do_sample,
            top_p=self.gen_cfg.top_p,
        )

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        proc_out = self.processor.process(images=None if not image_path else Image.open(image_path), text=prompt)
        inputs = {k: (v.to(self.model.device).unsqueeze(0) if self.torch.is_tensor(v) else v) for k, v in proc_out.items()}
        input_len = inputs["input_ids"].size(1)
        output = self.model.generate_from_batch(inputs, self.hf_gen_cfg, tokenizer=self.processor.tokenizer)
        gen_tokens = output[0, input_len:]
        return self.processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


class InternVLEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device: str = "cuda"):
        super().__init__(model_id, gen_cfg)
        import torch
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.T = T
        self.InterpolationMode = InterpolationMode
        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        ).eval().to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.generation_config = dict(
            do_sample=self.gen_cfg.do_sample,
            num_beams=1,
            max_new_tokens=self.gen_cfg.max_new_tokens,
        )

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        if image_path:
            pixel_values = self._load_image_for_internvl(image_path)
        else:
            pixel_values = None
        return self.model.chat(
            tokenizer=self.tokenizer,
            pixel_values=pixel_values,
            question=prompt,
            generation_config=self.generation_config
        ).strip()

    def _build_transform(self, input_size: int):
        return self.T.Compose([
            self.T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            self.T.Resize((input_size, input_size), interpolation=self.InterpolationMode.BICUBIC),
            self.T.ToTensor(),
            self.T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def _find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def _dynamic_preprocess(self, image: Image.Image, min_num=1, max_num=12, image_size=448):
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height
        target_ratios = set(
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_num and i * j >= min_num
        )
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
        target_aspect_ratio = self._find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size
        )
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]

        resized = image.resize((target_width, target_height))
        processed = []
        for i in range(target_aspect_ratio[0]):
            for j in range(target_aspect_ratio[1]):
                box = (
                    i * image_size,
                    j * image_size,
                    (i + 1) * image_size,
                    (j + 1) * image_size,
                )
                processed.append(resized.crop(box))
        return processed

    def _load_image_for_internvl(self, image_path: Path, input_size=448, max_num=12):
        image = Image.open(image_path).convert("RGB")
        transform = self._build_transform(input_size)
        images = self._dynamic_preprocess(image, image_size=input_size, max_num=max_num)
        pixel_values = [transform(img) for img in images]
        return self.torch.stack(pixel_values).to(self.model.device)


class DeepSeekVLEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import AutoModelForCausalLM
        from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
        from deepseek_vl2.utils.io import load_pil_images
        self.torch = torch
        self.processor = DeepseekVLV2Processor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        self.model = self.model.to(torch.bfloat16).cuda().eval()
        self.load_pil_images = load_pil_images

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        if image_path:
            conversation = [
                {"role": "<|User|>", "content": f"<image>\n<|ref|>{prompt}<|/ref|>.", "images": [str(image_path)]},
                {"role": "<|Assistant|>", "content": ""}
            ]
            pil_images = self.load_pil_images(conversation)
            prepare_inputs = self.processor(
                conversations=conversation,
                images=pil_images,
                force_batchify=True,
                system_prompt=""
            ).to(self.model.device)
        else:
            conversation = [
                {"role": "<|User|>", "content": f"{prompt}", "images": []},
                {"role": "<|Assistant|>", "content": ""}
            ]
            prepare_inputs = self.processor(
                conversations=conversation,
                images=None,
                force_batchify=True,
                system_prompt=""
            ).to(self.model.device)
        inputs_embeds = self.model.prepare_inputs_embeds(**prepare_inputs)
        outputs = self.model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.gen_cfg.max_new_tokens,
            do_sample=self.gen_cfg.do_sample,
            use_cache=True
        )
        answer = self.tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
        return answer.strip()


class KimiEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device_map: str = "auto"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map=device_map,
            trust_remote_code=True,
        )
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        content = []
        if image_path:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img = Image.open(image_path).convert("RGB") if image_path else None
        inputs = self.processor(text=text, images=img, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.gen_cfg.max_new_tokens,
                do_sample=self.gen_cfg.do_sample,
                temperature=self.gen_cfg.temperature,
                top_p=self.gen_cfg.top_p,
            )
        input_len = inputs["input_ids"].shape[1]
        gen_trimmed = generated_ids[0][input_len:]
        return self.processor.decode(gen_trimmed, skip_special_tokens=True).strip()


class LLaVAEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device: str = "cuda:0"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        self.torch = torch
        self.processor = LlavaNextProcessor.from_pretrained(model_id)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        ).to(device)

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        content = [{"type": "text", "text": prompt}]
        if image_path:
            content.append({"type": "image"})
        conversation = [{"role": "user", "content": content}]
        prompt_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        img = Image.open(image_path).convert("RGB") if image_path else None
        inputs = self.processor(images=img, text=prompt_text, return_tensors="pt").to(self.model.device, self.torch.float16)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.gen_cfg.max_new_tokens, do_sample=self.gen_cfg.do_sample)
        decoded = self.processor.decode(output[0], skip_special_tokens=True)
        return decoded.strip()


class Llama32VisionEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device_map: str = "auto"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import MllamaForConditionalGeneration, AutoProcessor
        self.torch = torch
        self.model = MllamaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        content = []
        if image_path:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        img = Image.open(image_path).convert("RGB") if image_path else None
        inputs = self.processor(images=img, text=input_text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=self.gen_cfg.max_new_tokens)
        decoded = self.processor.decode(output[0], skip_special_tokens=True)
        return decoded.strip()


class NVILAEvaluator(BaseEvaluator):
    def __init__(self, model_id: str, gen_cfg: GenerationConfig, device_map: str = "auto"):
        super().__init__(model_id, gen_cfg)
        import torch
        from transformers import AutoModel, GenerationConfig as HFGenConfig
        self.torch = torch
        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
        self.model.eval()
        self.gen_cfg = HFGenConfig(
            max_new_tokens=self.gen_cfg.max_new_tokens,
            do_sample=self.gen_cfg.do_sample,
            temperature=self.gen_cfg.temperature,
        )

    def generate(self, prompt: str, image_path: Optional[Path]) -> str:
        if image_path and image_path.exists():
            image = Image.open(image_path).convert("RGB")
            response = self.model.generate_content([image, prompt], generation_config=self.gen_cfg)
        else:
            response = self.model.generate_content([prompt], generation_config=self.gen_cfg)
        return response if isinstance(response, str) else str(response)


# ------------------------------
# Builder
# ------------------------------

def build_evaluator(args: argparse.Namespace) -> BaseEvaluator:
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )
    family = args.model_family
    if family == "openrouter":
        return OpenRouterEvaluator(args.model_id, gen_cfg, api_key=args.openrouter_api_key)
    if family == "qwen2.5-vl":
        return Qwen25VLEvaluator(args.model_id, gen_cfg, device_map=args.device_map)
    if family == "molmo":
        return MolmoEvaluator(args.model_id, gen_cfg, device=args.device)
    if family == "internvl":
        return InternVLEvaluator(args.model_id, gen_cfg, device=args.device)
    if family == "deepseek-vl2":
        return DeepSeekVLEvaluator(args.model_id, gen_cfg)
    if family == "kimi":
        return KimiEvaluator(args.model_id, gen_cfg, device_map=args.device_map)
    if family == "llava":
        return LLaVAEvaluator(args.model_id, gen_cfg, device=args.device)
    if family == "llama-vision":
        return Llama32VisionEvaluator(args.model_id, gen_cfg, device_map=args.device_map)
    if family == "nvila":
        return NVILAEvaluator(args.model_id, gen_cfg, device_map=args.device_map)
    raise ValueError(f"Unsupported model_family: {family}")


# ------------------------------
# Main
# ------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Unified BLEnD-Vis evaluation runner")
    parser.add_argument("--input", type=str, required=True, help="Input MCQ JSON")
    parser.add_argument("--output", type=str, required=True, help="Output results JSON")
    parser.add_argument("--task", type=str, choices=["original", "rephrased", "vqa"], required=True)
    parser.add_argument("--model_family", type=str, required=True,
                        choices=["openrouter", "qwen2.5-vl", "molmo", "internvl", "deepseek-vl2", "kimi", "llava", "llama-vision", "nvila"])
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--image_base_dir", type=str, default=str(IMAGES_DIR))
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--openrouter_api_key", type=str, default=os.getenv("OPENROUTER_API_KEY", ""))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    input_path = Path(args.input)
    output_path = Path(args.output)

    data = load_json(input_path)
    evaluator = build_evaluator(args)

    existing = []
    done_ids = set()
    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        done_ids = {r.get("MCQID") for r in existing}

    results = existing.copy()

    for item in tqdm(data, desc=f"Running {args.model_family}"):
        mcqid = item.get("MCQID")
        if mcqid in done_ids:
            continue
        prompt = get_prompt(item, args.task)
        image_path = None
        if args.task == "vqa":
            image_path = resolve_image_path(item.get("image_path"), args.image_base_dir)
        try:
            output = evaluator.generate(prompt, image_path)
            results.append({
                "MCQID": mcqid,
                "output": output,
                "answer_idx": item.get("answer_idx"),
                "task_type": args.task,
                "model": args.model_id,
            })
        except Exception as e:
            results.append({
                "MCQID": mcqid,
                "output": f"ERROR: {e}",
                "answer_idx": item.get("answer_idx"),
                "task_type": args.task,
                "model": args.model_id,
            })

    save_json(results, output_path)
    print(f"Saved {len(results)} results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
