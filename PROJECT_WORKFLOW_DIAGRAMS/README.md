# Explainable Fake News Detection & Real-Time Live News Verification Using RoBERTa

## Project Workflow & Architecture Diagrams Documentation

This directory contains the complete, high-resolution architectural blueprints and workflow diagrams for the project, formatted in **16:9 landscape** suitable for PowerPoint presentations, academic project reports, viva defense, and research papers.

---

## 📁 Generated Files in this Directory

| Diagram Title | PNG Image (300 DPI, 16:9) | Editable Draw.io (`.drawio`) | Editable Mermaid (`.mmd`) |
| :--- | :--- | :--- | :--- |
| **1. Main System Execution Workflow** | [`main_system_workflow.png`](./main_system_workflow.png) | [`main_system_workflow.drawio`](./main_system_workflow.drawio) | [`main_system_workflow.mmd`](./main_system_workflow.mmd) |
| **2. Model Training & Offline Evaluation** | [`model_training_workflow.png`](./model_training_workflow.png) | [`model_training_workflow.drawio`](./model_training_workflow.drawio) | [`model_training_workflow.mmd`](./model_training_workflow.mmd) |
| **3. Real-Time Live News Verification** | [`live_news_verification_workflow.png`](./live_news_verification_workflow.png) | [`live_news_verification_workflow.drawio`](./live_news_verification_workflow.drawio) | [`live_news_verification_workflow.mmd`](./live_news_verification_workflow.mmd) |
| **4. 4-Tier System Architecture Blueprint** | [`system_architecture.png`](./system_architecture.png) | [`system_architecture.drawio`](./system_architecture.drawio) | [`system_architecture.mmd`](./system_architecture.mmd) |

---

## 🏛️ Diagram Descriptions & Viva Presentation Guide

### 1. Main System Workflow (`main_system_workflow.png`)
Traces the execution path through all **7 functional stages** of the system:
1. **Stage 1 (Input Sources)**: Captures user custom claims, live breaking headlines from Google News RSS wires, or curated 6-class LIAR-2 benchmark cases.
2. **Stage 2 (Data Processing)**: Applies `clean_text()` regex sanitization and constructs structured multi-field prompts using `[SEP]` delimiters:
   ```text
   CLAIM: <statement> [SEP] JUSTIFICATION: <evidence> [SEP] SUBJECT: <topic> [SEP] SPEAKER: <source> [SEP] CONTEXT: <venue>
   ```
   Followed by Byte-Pair Encoding (BPE) tokenization (`max_length=256`).
3. **Stage 3 (AI Model Inference)**: Executes forward pass through the fine-tuned RoBERTa-base sequence classification model (12 Transformer layers, 768 hidden dimensions, 12 attention heads, 125M parameters) on NVIDIA GeForce RTX 3050 GPU using `bfloat16` precision.
4. **Stage 4 (Prediction)**: Evaluates argmax predicted class index ($0..5$) and calculates calibrated confidence score percentage.
5. **Stage 5 (Explainability)**: Generates full 6-class probability distribution and performs adjacent-tier ground-truth validation.
6. **Stage 6 (Live News Verification)**: Runs batch or single-item live news verification.
7. **Stage 7 (Final UI Output)**: Renders theme-adaptive verdict cards, interactive probability bar charts, and exportable data tables in Streamlit.

---

### 2. Model Training Pipeline (`model_training_workflow.png`)
Illustrates the offline deep learning training and evaluation pipeline:
- **Dataset**: `chengxuphd/liar2` from Hugging Face Hub (18,369 Train, 2,297 Validation, 2,296 Test).
- **Architecture**: `roberta-base` fine-tuned with Hugging Face `Trainer`.
- **Hyperparameters**: Effective Batch Size = 32 (16 per device $\times$ 2 grad accumulation), 3 Epochs (1,725 steps), AdamW Optimizer ($lr=2\times 10^{-5}$, weight decay 0.01), linear warmup (6%).
- **Hardware**: Hardware accelerated with `bf16=True` and gradient checkpointing on NVIDIA RTX 3050.
- **Results**:
  - Validation: **Accuracy: 72.27%** | **Macro-F1: 71.73%** | **Weighted-F1: 72.16%**
  - Test: **Accuracy: 73.48%** | **Macro-F1: 73.14%** | **Weighted-F1: 73.31%**
- **Persistence**: Saved to `liar2_roberta_base_6class_final/` as `model.safetensors` (498 MB).

---

### 3. Real-Time Live News Verification Workflow (`live_news_verification_workflow.png`)
Details the real-time news wire subsystem:
- **Wire Ingestion**: `urllib.request` + `xml.etree.ElementTree` parsing of Google News RSS feeds.
- **Topic Flexibility**: Preset categories (Top Stories, World, Business, Tech, Science) or custom search keyword routing.
- **Verification Modes**: Single-headline inspection card vs. one-click batch verification of all fetched stories.
- **Analytics**: Veracity count summaries, live distribution bar charts, and interactive tabular reports.

---

### 4. System Architecture Blueprint (`system_architecture.png`)
A formal 4-tier enterprise software architecture diagram:
- **Tier 1 (Presentation Layer)**: Streamlit Web UI (`app.py`, dark/light adaptive, multi-tab layout).
- **Tier 2 (Application & Orchestration Layer)**: Feed Fetcher, Text Preprocessor, Prompt Formatter, Evaluation Controller.
- **Tier 3 (Deep Learning & Runtime Layer)**: Transformers Pipeline, Cached Singleton (`@st.cache_resource`), PyTorch 2.6.0+cu124 CUDA runtime.
- **Tier 4 (Data & Persistence Layer)**: Safetensors model weights, Forensics CSV/JSON storage, LIAR-2 cache, Remote Google News RSS.

---

## 🛠️ How to Edit or Export

- **To view or edit in Draw.io / diagrams.net**: Go to [app.diagrams.net](https://app.diagrams.net/), click **File > Open From > Device**, and select any `.drawio` file.
- **To view or edit in Mermaid**: Open any `.mmd` file in VS Code with the Mermaid Preview extension or paste into [mermaid.live](https://mermaid.live).
- **To insert into PowerPoint**: Drag and drop any `.png` directly into your slides. The 16:9 aspect ratio matches standard modern widescreen slides perfectly without distortion.
