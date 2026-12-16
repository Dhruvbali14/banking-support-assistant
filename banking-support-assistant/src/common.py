"""Shared helpers: knowledge base loading and the Banking77 dataset."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "data" / "knowledge_base.json"
CLF_DIR = ROOT / "models" / "intent_clf"
LORA_DIR = ROOT / "models" / "lora_adapter"
RESULTS = ROOT / "results"


def load_kb(path=KB_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def intent_to_entries(kb):
    m = {}
    for e in kb:
        for i in e["intents"]:
            m.setdefault(i, []).append(e)
    return m


def load_banking77():
    """Returns (train, test, label_names); train/test are lists of (text, intent_name)."""
    from datasets import load_dataset
    try:
        ds = load_dataset("PolyAI/banking77")
        names = ds["train"].features["label"].names
        train = [(r["text"], names[r["label"]]) for r in ds["train"]]
        test = [(r["text"], names[r["label"]]) for r in ds["test"]]
    except Exception:  # mirror with the same data (MTEB)
        ds = load_dataset("mteb/banking77")
        train = [(r["text"], r["label_text"]) for r in ds["train"]]
        test = [(r["text"], r["label_text"]) for r in ds["test"]]
        names = sorted({l for _, l in train})
    return train, test, names
