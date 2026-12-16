# Domain-Specific Customer Support Assistant (Banking) – Project Report

**Category:** Fine-tuned LLM Applications  **Team / Name:** ________  **Date:** ________

## 1. Problem statement
Banking support teams receive repetitive queries (card delivery, declined payments, fees, top-ups, identity checks). Manually triaging and answering them is slow, and unconstrained chatbots risk inventing fees and policies. This project builds an assistant that **classifies** the query, **retrieves** the relevant policy and **drafts a grounded reply**, escalating to a human when unsure.

## 2. Scope of the MVP
Single domain (retail banking), single-turn text queries, 77 intents, 42 knowledge-base entries for a fictional "Demo Bank". Replies are drafts for agent review.

## 3. System design
(Insert the architecture diagram from README.) Components: DistilBERT intent classifier → MiniLM+FAISS retriever with intent boost → Qwen2.5-1.5B-Instruct LoRA generator → Streamlit UI. Escalation triggers: intent confidence < 0.5, best retrieval similarity < 0.25.

## 4. Datasets, models, licences, API dependencies, hosting
(Copy the table and the hosting table from README. Add the date you checked each licence.)

## 5. Implementation
- **5.1 Classifier:** base model, 4 epochs, lr 5e-5, batch 32, 90/10 train/val split of Banking77 train, evaluated on the official test split.
- **5.2 Knowledge base:** 42 entries, each tagged with the Banking77 intents it answers.
- **5.3 Retriever:** all-MiniLM-L6-v2 embeddings, FAISS inner-product index, +0.15 score boost for entries matching the predicted intent.
- **5.4 Generator:** LoRA (r=16, alpha=32, all attention + MLP projections), N examples, 2 epochs, lr 2e-4, loss on reply tokens only. Training data: Banking77 queries + KB text + templated tone; ~12% negative examples (irrelevant context → escalate); 10% examples with a wrong intent label for robustness.
- **5.5 Safety path:** two escalation checks; the system prompt forbids inventing fees, limits, timeframes or phone numbers.

## 6. Results
| Component | Metric | Value |
|---|---|---|
| Classifier | Test accuracy | ___ |
| Classifier | Test macro-F1 | ___ |
| Retriever (semantic only) | Recall@1 / @3 / @5 | ___ / ___ / ___ |
| Retriever (+ intent boost) | Recall@1 / @3 / @5 | ___ / ___ / ___ |

| Generator variant | ROUGE-1 | ROUGE-L | Unsupported-number rate | Human relevance | Correctness | Tone |
|---|---|---|---|---|---|---|
| Base, no context | | | | | | |
| Base + retrieved context | | | | | | |
| LoRA + retrieved context | | | | | | |

**Discussion points:** Which intents are confused most (see `top_confusions`)? Did the intent boost help? Did retrieval reduce unsupported numbers compared with no context? Did LoRA improve tone or adherence beyond the base model with context? Show 3 good and 3 bad examples.

## 7. Limitations and risks
Synthetic KB and templated targets; short single-turn queries only; no real customer data; possible hallucination remains even with retrieval, so every draft needs human review; classifier trained on a public dataset whose phrasing may differ from a specific bank's customers; fairness and language coverage (English only).

## 8. Future work
Multi-turn memory, sentiment/urgency detection for prioritisation, feedback logging for continual fine-tuning, a real bank's FAQ, human-written reply data, a cross-encoder re-ranker.

## 9. References
Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders* (Banking77). Sanh et al. (2019), DistilBERT. Hu et al. (2021), LoRA. Reimers & Gurevych (2019), Sentence-BERT. Johnson et al. (2019), FAISS. Qwen Team, Qwen2.5 technical report.
