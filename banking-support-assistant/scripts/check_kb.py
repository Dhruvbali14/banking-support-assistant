"""Sanity-check that the knowledge base covers every Banking77 intent (offline)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
kb = json.load(open(root / "data" / "knowledge_base.json", encoding="utf-8"))
labels = [l.strip() for l in open(root / "data" / "banking77_labels.txt", encoding="utf-8") if l.strip()]
covered = {i for e in kb for i in e["intents"]}
print(f"{len(kb)} KB entries, {len(labels)} intents")
print("uncovered intents:", [l for l in labels if l not in covered] or "none")
print("unknown intents in KB:", [c for c in covered if c not in labels] or "none")
