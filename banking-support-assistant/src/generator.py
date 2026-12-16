"""Response generators: local (base or LoRA fine-tuned Qwen), template fallback, or hosted API."""
import os
from contextlib import nullcontext
from pathlib import Path

from prompts import ESCALATION


class LocalGenerator:
    def __init__(self, base="Qwen/Qwen2.5-1.5B-Instruct", adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        self.has_adapter = False
        if adapter and Path(adapter).exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            self.has_adapter = True
        self.model = model.to(self.device).eval()

    def generate(self, messages, max_new_tokens=200, use_adapter=True):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        ctx = self.model.disable_adapter() if (self.has_adapter and not use_adapter) else nullcontext()
        with self.torch.no_grad(), ctx:
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class TemplateGenerator:
    """No-LLM fallback: returns the top retrieved answer in a polite wrapper (useful on CPU-only machines)."""

    def generate(self, messages, **_):
        user = messages[-1]["content"]
        if "[1] " not in user:
            return ESCALATION
        first = user.split("[1] ", 1)[1].split("\n\n", 1)[0]
        body = first.split(": ", 1)[1] if ": " in first else first
        return f"Thank you for contacting Demo Bank. {body} Is there anything else I can help you with?"


class APIGenerator:
    """Hosted-API generator (Anthropic). Needs ANTHROPIC_API_KEY. Model via env SUPPORT_API_MODEL."""

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.environ.get("SUPPORT_API_MODEL", "claude-haiku-5-5")

    def generate(self, messages, max_new_tokens=300, **_):
        system = messages[0]["content"]
        resp = self.client.messages.create(model=self.model, max_tokens=max_new_tokens, system=system,
                                           messages=[m for m in messages if m["role"] != "system"])
        return resp.content[0].text.strip()


def make_generator(mode, adapter=None, base="Qwen/Qwen2.5-1.5B-Instruct"):
    if mode == "local":
        return LocalGenerator(base, adapter)
    if mode == "api":
        return APIGenerator()
    return TemplateGenerator()
