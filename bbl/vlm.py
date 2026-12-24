import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MIN_PIXELS = 1280 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28          # VLMEvalKit value
# 3.2 MP fits a 24 GB GPU without flash-attention; above about 4 MP memory spills into system RAM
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


QWEN35_ID = "Qwen/Qwen3.5-9B"
QWEN35_LONGEST_EDGE = 2048            # DocIntent setting


class Qwen35:
    def __init__(self, model_id=QWEN35_ID, longest_edge=QWEN35_LONGEST_EDGE, max_new_tokens=128):
        from transformers import Qwen3_5ForConditionalGeneration
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.longest_edge = longest_edge
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def answer(self, image: Image.Image, prompt: str) -> str:
        if max(image.size) > self.longest_edge:
            s = self.longest_edge / max(image.size)
            image = image.resize((round(image.width * s), round(image.height * s)), Image.BICUBIC)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.template(messages)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        pred = self.processor.batch_decode(new, skip_special_tokens=True)[0]
        return pred.replace("<think>", "").replace("</think>", "").strip()

    def template(self, messages) -> str:
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)


INTERNVL_ID = "OpenGVLab/InternVL3_5-8B-HF"
INTERNVL_LONGEST_EDGE = 2048
INTERNVL_MAX_PATCHES = 12             # official dynamic tiling, plus a thumbnail tile


class InternVL35(Qwen35):
    def __init__(self, model_id=INTERNVL_ID, longest_edge=INTERNVL_LONGEST_EDGE,
                 max_patches=INTERNVL_MAX_PATCHES, max_new_tokens=128):
        from transformers import InternVLForConditionalGeneration
        self.model = InternVLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.image_processor.crop_to_patches = True
        self.processor.image_processor.max_patches = max_patches
        self.longest_edge = longest_edge
        self.max_new_tokens = max_new_tokens

    def template(self, messages) -> str:
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
