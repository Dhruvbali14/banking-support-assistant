"""Prompt format shared by training and inference (they MUST match)."""

SYSTEM = (
    "You are a courteous customer support agent for Demo Bank. "
    "Answer using ONLY the provided policy context. "
    "If the context does not answer the question, say you are escalating to a human agent. "
    "Never invent fees, limits, timeframes or phone numbers. Keep replies under 120 words."
)

ESCALATION = (
    "Thank you for contacting Demo Bank. I want to make sure you get accurate help with this, "
    "so I am passing your request to a human support agent who will follow up with you shortly."
)


def build_messages(query, intent, entries):
    if entries:
        ctx = "\n\n".join(f"[{i + 1}] {e['title']}: {e['text']}" for i, e in enumerate(entries))
    else:
        ctx = "(none)"
    user = f"Detected intent: {intent}\n\nPolicy context:\n{ctx}\n\nCustomer message: {query}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
