[README.md](https://github.com/user-attachments/files/36467530/README.md)
# Domain-Specific Customer Support Assistant (Banking)

**Category:** Fine-tuned LLM Applications  
**What it does:** classifies a customer's banking query, retrieves the relevant support policy, and drafts a grounded reply. Low-confidence or out-of-scope queries are escalated to a human agent instead of being answered.

```
Customer query
   │
   ▼
[1] Intent classifier   DistilBERT fine-tuned on Banking77 (77 intents)      → intent + confidence
   │  confidence < 0.5 ───────────────────────────────────────────────────┐
   ▼                                                                       │
[2] Retriever           MiniLM embeddings + FAISS + predicted-intent boost  → top-3 policy entries
   │  best similarity < 0.25 ─────────────────────────────────────────────┤
   ▼                                                                       ▼
[3] Generator           Qwen2.5-1.5B-Instruct (+ LoRA adapter, see status)   Escalate to human agent
   ▼
[4] Streamlit UI        intent, sources used, draft reply, escalation flag
```

Why this is more than a prompt wrapper: a fine-tuned classifier, a retrieval layer with intent-aware re-ranking, a confidence-based safety path, and measured evaluation of each stage.

---

## Results (from the Colab run)

### 1. Intent classifier: DistilBERT fine-tuned on Banking77

Evaluated on the official Banking77 test split (3,080 queries, 77 classes).

| Metric | Value |
|---|---|
| Test accuracy | **91.04%** |
| Test macro-F1 | **0.9104** |
| Classes with F1 ≥ 0.95 | 25 of 77 |
| Classes with F1 < 0.85 | 10 of 77 |

**Weakest classes (F1):** `topping_up_by_card` 0.74, `why_verify_identity` 0.78, `balance_not_updated_after_bank_transfer` 0.79, `verify_my_identity` 0.80, `transfer_into_account` 0.83, `transfer_not_received_by_recipient` 0.83, `pending_transfer` 0.83, `transfer_timing` 0.84.

**Most frequent confusions** (true → predicted, count in test set):

| True intent | Predicted | Count | Same KB entry? |
|---|---|---|---|
| why_verify_identity | verify_my_identity | 9 | yes |
| balance_not_updated_after_bank_transfer | transfer_timing | 5 | no |
| card_arrival | card_delivery_estimate | 4 | yes |
| card_delivery_estimate | card_arrival | 4 | yes |
| top_up_by_bank_transfer_charge | transfer_fee_charged | 4 | no |
| declined_transfer | declined_card_payment | 4 | no |
| reverted_card_payment? | declined_card_payment | 4 | no |
| beneficiary_not_allowed | failed_transfer | 4 | no |

Takeaway: the errors are mostly between near-synonymous intents (transfer timing/pending/not-received, card arrival/delivery, the two identity-verification intents). Of the 59 errors in the 15 most common confusion pairs, 29 (about half) fall on intents that share the same knowledge-base entry, so the customer would still receive the right policy text.

### 2. Retriever: recall@k on 300 Banking77 test queries

A retrieval is a hit if any of the top-k entries is tagged with the query's true intent.

| Retrieval mode | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|
| Semantic only (MiniLM + FAISS) | 66.7% | 83.0% | 88.3% |
| Semantic + predicted-intent boost | **86.0%** | **93.7%** | **97.3%** |

The intent classifier lifts recall@1 by about 19 points. This shows the classify-then-retrieve design earns its place, rather than retrieval alone. The boost uses the classifier's prediction, not the gold label, so the numbers include classifier errors.

### 3. Generator: 40 test queries, three variants

| Variant | ROUGE-1 | ROUGE-L | Replies with numbers not found in retrieved context* |
|---|---|---|---|
| Base Qwen2.5-1.5B, no context | 0.208 | 0.123 | 10.0% |
| Base Qwen2.5-1.5B + retrieved context | **0.448** | **0.344** | 32.5% |
| "LoRA" + retrieved context | 0.448 | 0.344 | 32.5% |

ROUGE is measured against the matching knowledge-base policy text. Retrieved context roughly doubles ROUGE-1 and nearly triples ROUGE-L, so replies become grounded in the policy.

**Reading the numbers correctly:**
- **\*The unsupported-number metric is misleading for the with-context rows.** It counts any digit not present in the retrieved text. With context, the model often writes numbered step lists ("1. Tap Forgot passcode… 2. …"), which adds digits that are not in the policy. In the 20 rows saved for manual rating, 6 of 20 with-context replies used a numbered list versus 2 of 20 without context. Without context, the model mostly says it does not have the information (11 of 20 replies), which has no numbers to flag. The metric needs refining before it supports a hallucination claim, for example by ignoring list markers. In the saved samples, with-context replies copy the policy steps accurately.
- **The LoRA row is not a real result.** It is identical to the base-with-context row to every digit, and `models/lora_adapter` is not in the output archive. This means the adapter was not trained or not loaded, so the generator ran as the base model. See "Status and next step" below.

**Example (query: "Something is wrong with my passcode"):**
- No context: asks the customer for more details and gives no solution.
- With context: tells the customer to tap *Forgot passcode*, confirm the phone number with a one-time code, verify with a selfie, then set a new passcode (matches the policy entry).

### 4. Human evaluation

`results/manual_rating.csv` holds 20 queries × 3 variants (60 rows) with empty `relevance_1to5`, `correctness_1to5` and `tone_1to5` columns. **These still need to be rated by hand** before the report can include human-evaluation numbers.

---

## Status and next step

| Component | Status |
|---|---|
| Knowledge base (42 entries, covers all 77 intents) | Done |
| Intent classifier | Trained and evaluated |
| Retriever | Evaluated |
| Generator, base model with retrieved context | Evaluated |
| Generator, LoRA fine-tuned | **Not completed.** No adapter in the outputs, and the "LoRA" evaluation row duplicates the base model |
| Manual rating | Not started |

To finish the fine-tuning component, run in Colab (T4 GPU):
```
!python src/train_lora.py --n 2000 --epochs 2     # creates models/lora_adapter
!python src/evaluate.py generation --n 40         # re-run so the LoRA row is real
```
Then check that the `lora_with_context` numbers now **differ** from `base_with_context`. If they are still identical, the adapter was not found. If the LoRA run cannot be completed in time, report the generator honestly as "base LLM + retrieval + escalation" and keep the classifier as the fine-tuned component. Do not label the LoRA row as a result.

---

## Datasets, models, licences, dependencies (declare these in your submission)

| Item | Role | Licence | Notes |
|---|---|---|---|
| [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | Real customer queries, 77 intents; trains classifier, seeds SFT queries | CC BY 4.0 | Cite Casanueva et al., 2020 |
| `data/knowledge_base.json` | 42 support/policy entries for a **fictional "Demo Bank"** | Original work (this project) | Fees, limits and timelines are invented. Replace with a real bank's public FAQ for a real deployment |
| `distilbert-base-uncased` | Intent classifier base | Apache 2.0 | |
| `sentence-transformers/all-MiniLM-L6-v2` | Embeddings | Apache 2.0 | |
| `Qwen/Qwen2.5-1.5B-Instruct` | Generator base (LoRA target) | Apache 2.0 | Check the model card before submitting |
| FAISS (MIT), PyTorch / Transformers / PEFT / Datasets (BSD / Apache 2.0), Streamlit (Apache 2.0) | Libraries | Permissive | |
| Anthropic API *(optional, `--generator api`)* | Alternative generator | Anthropic commercial terms | Needs `ANTHROPIC_API_KEY`; not used in the results above |

**Verify each licence on its page before submitting.**

## Hosting / compute requirements

| Stage | Needs |
|---|---|
| Classifier training | Colab free T4, ~5-10 min |
| LoRA training (2,000 examples, 2 epochs) | Colab free T4, ~30-60 min |
| Inference: classifier + retriever + template generator | CPU only, a few hundred MB RAM |
| Inference: local Qwen generator | GPU (T4) recommended; CPU works but takes ~10-30 s/reply |
| Demo | `streamlit run app.py` locally, or Hugging Face Spaces |

## How to run

```bash
pip install -r requirements.txt
python scripts/check_kb.py                     # KB covers all 77 intents (offline)

python src/train_classifier.py                 # → models/intent_clf, results/classifier_eval.json
python src/evaluate.py retrieval               # → results/retrieval_eval.json
python src/train_lora.py --n 2000 --epochs 2   # → models/lora_adapter (needs a GPU)
python src/evaluate.py generation --n 40       # → results/generation_eval.json + manual_rating.csv

python src/pipeline.py local                   # CLI test ("template" if no GPU)
streamlit run app.py                           # demo UI
```
In Colab put `!` before each shell command and run them in separate cells. Colab cannot show the Streamlit UI directly, so download `models/` and run the app on your own machine.

## Limitations

- The generator's training replies are **composed from knowledge-base text with templated tone** (greeting, empathy, closing), not written by human agents, so fine-tuning would teach grounding and tone rather than rich paraphrasing.
- The knowledge base is synthetic, so correctness is measured against it, not against a real bank's policies.
- The retrieval hit criterion is intent-tag based. It checks that an entry for the right intent was retrieved, not that the reply fully answered the customer.
- The generation evaluation uses only 40 queries, and one of its metrics has the list-numbering flaw described above.
- Banking77 queries are short, single-turn and English-only.
- No real customer data is used. A real deployment would need PII handling and human review of every draft.

## Layout

```
app.py                     Streamlit demo
data/knowledge_base.json   42 policy entries tagged with Banking77 intents
data/banking77_labels.txt  intent names (offline KB check)
src/common.py prompts.py   shared loading + prompt format
src/train_classifier.py classifier.py
src/retriever.py
src/sft_data.py train_lora.py generator.py
src/pipeline.py evaluate.py
scripts/check_kb.py
results/                   classifier_eval.json, retrieval_eval.json, generation_eval.json, manual_rating.csv
REPORT.md                  report skeleton to fill with the numbers above
```
