"""Evaluation for the retriever and the generator.

  python src/evaluate.py retrieval            # recall@k, semantic-only vs intent-boosted
  python src/evaluate.py generation --n 40    # base vs base+context vs LoRA+context
"""
import argparse
import csv
import json
import random
import re

import numpy as np

from classifier import IntentClassifier
from common import CLF_DIR, LORA_DIR, RESULTS, intent_to_entries, load_banking77, load_kb
from prompts import build_messages
from retriever import Retriever


def sample_test(test, covered, n, seed=0):
    rows = [r for r in test if r[1] in covered]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def eval_retrieval(n):
    _, test, _ = load_banking77()
    kb = load_kb()
    covered = set(intent_to_entries(kb))
    rows = sample_test(test, covered, n)
    ret, clf = Retriever(kb), IntentClassifier(CLF_DIR)
    ks = (1, 3, 5)
    hits = {m: {k: 0 for k in ks} for m in ("semantic_only", "semantic+predicted_intent")}
    for q, gold in rows:
        pred = clf.predict(q)["intent"]
        for mode, intent in (("semantic_only", None), ("semantic+predicted_intent", pred)):
            res = ret.search(q, k=max(ks), intent=intent)
            for k in ks:
                if any(gold in r["entry"]["intents"] for r in res[:k]):
                    hits[mode][k] += 1
    out = {"n_queries": len(rows), "recall_at_k": {m: {f"@{k}": v / len(rows) for k, v in d.items()}
                                                     for m, d in hits.items()}}
    (RESULTS / "retrieval_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


NUM = re.compile(r"\d+")


def eval_generation(n):
    from generator import LocalGenerator
    from rouge_score import rouge_scorer
    _, test, _ = load_banking77()
    kb = load_kb()
    by_intent = intent_to_entries(kb)
    rows = sample_test(test, set(by_intent), n, seed=1)
    ret, clf = Retriever(kb), IntentClassifier(CLF_DIR)
    gen = LocalGenerator(adapter=LORA_DIR)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    variants = {"base_no_context": (False, False), "base_with_context": (True, False), "lora_with_context": (True, True)}
    agg = {v: {"rouge1": [], "rougeL": [], "unsupported_number": []} for v in variants}
    samples = []
    for q, gold in rows:
        pred = clf.predict(q)["intent"]
        entries = [h["entry"] for h in ret.search(q, k=3, intent=pred)]
        ref = by_intent[gold][0]["text"]
        ctx_text = " ".join(e["text"] for e in entries)
        row = {"query": q, "gold_intent": gold, "pred_intent": pred, "reference": ref}
        for name, (use_ctx, use_lora) in variants.items():
            msgs = build_messages(q, pred, entries if use_ctx else [])
            out = gen.generate(msgs, use_adapter=use_lora)
            sc = scorer.score(ref, out)
            agg[name]["rouge1"].append(sc["rouge1"].fmeasure)
            agg[name]["rougeL"].append(sc["rougeL"].fmeasure)
            # hallucination proxy: numbers in the reply that appear nowhere in the retrieved policy text
            nums = set(NUM.findall(out))
            agg[name]["unsupported_number"].append(float(bool(nums - set(NUM.findall(ctx_text)))))
            row[name] = out
        samples.append(row)
    summary = {v: {m: float(np.mean(x)) for m, x in d.items()} for v, d in agg.items()}
    summary["n"] = len(rows)
    (RESULTS / "generation_eval.json").write_text(json.dumps(summary, indent=2))
    with open(RESULTS / "manual_rating.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "variant", "reply", "relevance_1to5", "correctness_1to5", "tone_1to5"])
        for s in samples[:20]:
            for v in variants:
                w.writerow([s["query"], v, s[v], "", "", ""])
    print(json.dumps(summary, indent=2))
    print("Fill results/manual_rating.csv by hand for the human-evaluation section of the report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["retrieval", "generation"])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    eval_retrieval(a.n) if a.task == "retrieval" else eval_generation(min(a.n, 40))
