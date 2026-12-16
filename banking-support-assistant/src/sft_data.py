"""Build supervised fine-tuning data for the response generator.

Real customer queries come from Banking77. The target replies are composed from the knowledge-base answer
with varied greetings / empathy / closings (so the model learns tone + grounding), plus negative examples
where the retrieved context is irrelevant and the correct behaviour is to escalate.
"""
import random

from common import intent_to_entries
from prompts import ESCALATION, build_messages

GREETINGS = ["Hello,", "Hi there,", "Thank you for contacting Demo Bank.", "Thanks for reaching out."]
URGENT = {"lost_or_stolen_card", "compromised_card", "lost_or_stolen_phone", "card_swallowed",
          "card_payment_not_recognised", "cash_withdrawal_not_recognised",
          "direct_debit_payment_not_recognised", "transaction_charged_twice",
          "wrong_amount_of_cash_received", "declined_card_payment", "declined_cash_withdrawal",
          "declined_transfer", "failed_transfer", "top_up_failed", "unable_to_verify_identity"}
EMPATHY_URGENT = ["I'm sorry about this, and I understand how stressful it can be.",
                  "I'm sorry for the trouble, let's get this sorted.",
                  "I understand this is worrying, so here is what to do."]
EMPATHY_NORMAL = ["Happy to help with this.", "Here is how this works.", "Good question.", ""]
CLOSINGS = ["Is there anything else I can help you with?", "Let us know if you need anything further.",
            "If this does not solve it, just reply and we will take a closer look.", ""]


def compose_reply(entry, intent, rng):
    parts = [rng.choice(GREETINGS),
             rng.choice(EMPATHY_URGENT if intent in URGENT else EMPATHY_NORMAL),
             entry["text"], rng.choice(CLOSINGS)]
    return " ".join(p for p in parts if p).strip()


def build_sft(train_rows, kb, n=2000, neg_frac=0.12, wrong_intent_frac=0.1, seed=0):
    """train_rows: list of (query, intent). Returns list of {"messages": [...], "answer": str}."""
    rng = random.Random(seed)
    by_intent = intent_to_entries(kb)
    covered = [r for r in train_rows if r[1] in by_intent]
    rng.shuffle(covered)
    all_intents = sorted(by_intent)
    data = []
    for query, intent in covered[:n]:
        gold = rng.choice(by_intent[intent])
        if rng.random() < neg_frac:  # negative: irrelevant context -> escalate
            other = rng.choice([e for e in kb if intent not in e["intents"]])
            data.append({"messages": build_messages(query, rng.choice(all_intents), [other]),
                         "answer": ESCALATION})
            continue
        ctx = [gold]
        if rng.random() < 0.5:  # add a distractor so the model learns to pick the relevant source
            ctx.append(rng.choice([e for e in kb if e is not gold and intent not in e["intents"]]))
            rng.shuffle(ctx)
        shown = rng.choice(all_intents) if rng.random() < wrong_intent_frac else intent  # robust to classifier errors
        data.append({"messages": build_messages(query, shown, ctx), "answer": compose_reply(gold, intent, rng)})
    return data
