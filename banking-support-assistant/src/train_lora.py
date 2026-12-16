"""LoRA fine-tune Qwen2.5-1.5B-Instruct as the support-reply generator.

Usage (Colab T4): python src/train_lora.py --n 2000 --epochs 2
"""
import argparse

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from common import LORA_DIR, load_banking77, load_kb
from sft_data import build_sft


class SFTSet(Dataset):
    def __init__(self, rows, tok, max_len=768):
        self.items = []
        for r in rows:
            prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(r["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]  # loss only on the reply tokens
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {"input_ids": self.items[i][0], "labels": self.items[i][1]}


def make_collator(pad_id):
    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), m), -100, dtype=torch.long)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=2000, help="number of SFT examples")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default=str(LORA_DIR))
    args = ap.parse_args()

    train, _, _ = load_banking77()
    rows = build_sft(train, load_kb(), n=args.n)
    print("SFT examples:", len(rows))

    tok = AutoTokenizer.from_pretrained(args.base)
    # fp32 base weights + fp16 autocast: slower than pure fp16 but avoids fp16-gradient errors on T4
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir="ckpt_lora", num_train_epochs=args.epochs, per_device_train_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
        logging_steps=10, save_strategy="no", fp16=torch.cuda.is_available(), report_to="none",
        gradient_checkpointing=False)  # already enabled on the model
    Trainer(model=model, args=targs, train_dataset=SFTSet(rows, tok),
            data_collator=make_collator(tok.pad_token_id)).train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved adapter ->", args.out)


if __name__ == "__main__":
    main()
