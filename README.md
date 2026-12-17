# Customer-Support Intent Understanding & Response Assistant

**Author:** Su Myat Zaw

An end-to-end NLP pipeline on the [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) that understands incoming customer messages, routes them to the right team, and suggests a controlled reply.

## Business problem

Customer-support volume grows faster than headcount. Every inbound message must be understood, routed to the right team or automated flow, and answered. Manual or keyword-based triage leads to slow first responses, mis-routing, inconsistent answers, and agents spending time on repetitive requests.

## Approach

The problem is formulated as three coupled NLP tasks:

1. **Intent classification** — multi-class text classification over 27 fine-grained intents, evaluated by macro-F1
2. **Category routing** — 11 coarse categories, obtained hierarchically from the intent and evaluated separately, because routing accuracy is what matters operationally
3. **Response suggestion** — retrieval of the best approved reply template for the predicted intent, rather than free generation, for safety and consistency

On top of this sits a confidence-based escalation policy: the system automates only when it is confident enough, otherwise it hands over to a human.

The pipeline covers ingestion and validation, text preprocessing with slot masking (for example `{{Order Number}}`), word + character TF–IDF feature extraction, model comparison (Complement Naive Bayes, Logistic Regression, Linear SVM baselines, with an optional fine-tuned DistilBERT), confidence-gate calibration, response retrieval, robustness testing with injected noise, and error analysis.

## Key results

- Held-out test intent accuracy and macro-F1: **1.0000** on the Bitext test split
- Category routing accuracy: **1.0000**
- Word + character TF–IDF validation macro-F1: **0.9994**, versus 0.9932 for word-only features, with much better robustness under character noise

> **Important caveat:** Bitext is synthetically generated from templates, so these scores are an upper bound from a controlled dataset — not expected performance on real customer tickets, which are messier and less separable. The notebook discusses this sim-to-real gap honestly and recommends a shadow-mode pilot on real tickets before any customer-facing automation.

## Files

| File | Description |
|---|---|
| [customer-support-nlp-pipeline.html](customer-support-nlp-pipeline.html) | Full executed notebook export |

GitHub shows HTML files as code, so use the rendered view to read the notebook as a web page:

**[View the rendered notebook](https://htmlpreview.github.io/?https://github.com/Sumyatzaw/customer-support-nlp-pipeline/blob/main/customer-support-nlp-pipeline.html)**

## Dataset

[Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — about 26.9k utterances with intent, category, example response, and linguistic-variation flags. The dataset itself is not included in this repository; download it from Hugging Face.
