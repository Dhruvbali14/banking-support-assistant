"""End-to-end pipeline: classify -> retrieve -> generate, with confidence-based escalation."""
import time

from classifier import IntentClassifier
from common import CLF_DIR, LORA_DIR, load_kb
from generator import make_generator
from prompts import ESCALATION, build_messages
from retriever import Retriever


class SupportAssistant:
    def __init__(self, clf_dir=CLF_DIR, adapter_dir=LORA_DIR, generator="local",
                 conf_threshold=0.5, min_retrieval=0.25, k=3):
        self.clf = IntentClassifier(clf_dir)
        self.kb = load_kb()
        self.retriever = Retriever(self.kb)
        self.gen = make_generator(generator, adapter_dir)
        self.conf_threshold, self.min_retrieval, self.k = conf_threshold, min_retrieval, k

    def answer(self, query):
        t0 = time.time()
        pred = self.clf.predict(query)
        base = {"query": query, "intent": pred["intent"], "confidence": pred["confidence"], "top_intents": pred["top"]}
        if pred["confidence"] < self.conf_threshold:
            return {**base, "escalated": True, "reason": "low intent confidence", "sources": [],
                    "draft": ESCALATION, "latency_s": time.time() - t0}
        hits = self.retriever.search(query, k=self.k, intent=pred["intent"])
        if not hits or hits[0]["score"] < self.min_retrieval:
            return {**base, "escalated": True, "reason": "no relevant policy found", "sources": [],
                    "draft": ESCALATION, "latency_s": time.time() - t0}
        entries = [h["entry"] for h in hits]
        draft = self.gen.generate(build_messages(query, pred["intent"], entries))
        return {**base, "escalated": False, "reason": "", "draft": draft, "latency_s": time.time() - t0,
                "sources": [{"id": h["entry"]["id"], "title": h["entry"]["title"],
                             "score": round(h["score"], 3)} for h in hits]}


if __name__ == "__main__":
    import sys
    bot = SupportAssistant(generator=sys.argv[1] if len(sys.argv) > 1 else "template")
    for q in ["My card still hasn't arrived, it's been two weeks", "Why was I charged twice at a shop?",
              "What's the weather like tomorrow?"]:
        r = bot.answer(q)
        print(f"\nQ: {q}\n intent={r['intent']} ({r['confidence']:.2f}) escalated={r['escalated']}\n A: {r['draft']}")
