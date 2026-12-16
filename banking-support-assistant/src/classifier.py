"""Inference wrapper for the fine-tuned intent classifier."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class IntentClassifier:
    def __init__(self, model_dir):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, text, top_k=3):
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=64)
        probs = torch.softmax(self.model(**enc).logits[0], -1)
        p, idx = probs.topk(top_k)
        top = [(self.id2label[int(i)], float(s)) for s, i in zip(p, idx)]
        return {"intent": top[0][0], "confidence": top[0][1], "top": top}
