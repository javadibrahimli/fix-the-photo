"""Frozen Qwen2.5-VL-7B-Instruct, configured like VLMEvalKit's "Qwen2.5-VL-7B-Instruct" entry.

VLMEvalKit: min_pixels=1280*28*28, max_pixels=16384*28*28, top_k=1 (i.e. greedy),
no system prompt. max_pixels is configurable because the full 12.8 MP budget
can exceed 24 GB on large phone photos; any deviation is recorded in the run config.
"""
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MIN_PIXELS = 1280 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28          # VLMEvalKit value
# Used in this project: on a 24 GB RTX 4090 without flash-attention, images above
# ~4 MP spill into shared system memory (a 9.4 MP photo took 409 s / 52 GB peak).
# At 4096*28*28 (3.2 MP) the worst case is 2.2 s / 20.1 GB.
PROJECT_MAX_PIXELS = 4096 * 28 * 28


class QwenVL:
    def __init__(self, model_id=MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                 max_new_tokens=128, attn_implementation="sdpa"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda",
            attn_implementation=attn_implementation).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels)
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def answer(self, image: Image.Image, prompt: str) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()
