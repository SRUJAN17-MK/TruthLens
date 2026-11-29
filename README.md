# TruthLens: Explainable Fake News Detection & Real-Time Live News Verification Using RoBERTa

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**TruthLens** is an end-to-end, deep learning-powered platform for detecting news veracity across **6 fine-grained truthfulness levels**. Built upon fine-tuned **RoBERTa-base** (125M parameters) on the benchmark **LIAR-2** dataset, TruthLens couples transformer-based claim classification with live breaking news verification and explainable probability distributions.

---

## 👥 Project Team

| Name | Student Registration Number (SRN) |
|---|---|
| **Srujan Gowda A** | `24SUUBECS2129` |
| **Srujan K R** | `24SUUBECS2130` |
| **Srujan M K** | `24SUUBECS2132` |
| **Srujan M K** | `24SUUBECS2133` |
| **Srinivas L** | `24SUUBECS2121` |

---

## 🌟 Key Features

1. **📡 Real-Time Live News Verification**
   - Connects to live RSS news wires across multiple categories (Top Stories, World, Business, Technology, Science & Health).
   - Instant individual headline classification or one-click batch verification with veracity distribution charts.

2. **🧪 6-Class Fine-Grained Veracity Rating**
   - Implements the official PolitiFact / LIAR-2 veracity spectrum:
     - 🔥 **Pants on Fire**: Complete fabrications with zero credible basis.
     - ❌ **False**: Statements that are fundamentally inaccurate.
     - ⚠️ **Barely True**: Contains a kernel of truth but omits critical context.
     - ⚖️ **Half True**: Partially accurate with significant omissions.
     - 🔍 **Mostly True**: Accurate overall, needing minor clarification.
     - ✅ **True**: Completely accurate and backed by verified evidence.

3. **🔍 Custom Claim Detector**
   - Analyze any custom headline, political statement, or viral claim with optional context (speaker, subject, venue, justification).

4. **📊 Comprehensive Model Forensics & Metrics**
   - Displays real validation and test set confusion matrices, per-class precision/recall/F1 breakdowns, and confidence analysis.

5. **📈 Performance Improvement & Accuracy Analysis**
   - Detailed contrast between theoretical un-fine-tuned baseline (~16.7%) and the fine-tuned RoBERTa model (**73.48% Test Accuracy**, **73.14% Macro-F1**).
   - In-depth documentation of improvement techniques (BPE tokenization, multi-field formatting, AdamW with warmup, bfloat16 mixed precision).

6. **🎨 Explainability & Probability Distribution Visualizations**
   - High-resolution 6-demo gradient probability distribution graphs showing model certainty across the veracity spectrum.

---

## 📐 System Architecture & Workflows

TruthLens features an end-to-end architecture with complete workflow diagrams available in the [`PROJECT_WORKFLOW_DIAGRAMS/`](PROJECT_WORKFLOW_DIAGRAMS/) folder:

- **System Architecture**: Complete pipeline from input sources to RoBERTa contextual encoder, classification head, and UI dashboard.
- **Main System Workflow**: User interaction, data processing, tokenization, inference, and explainability rendering.
- **Model Training Workflow**: LIAR-2 dataset preprocessing, structured multi-field tokenization, fine-tuning with bfloat16 on RTX 3050, and checkpoint selection.
- **Live News Verification Workflow**: Live RSS feed ingestion, XML parsing, batch inference, and veracity distribution summary.

---

## 📊 Benchmark Evaluation Results

Evaluated on the official **LIAR-2** test set (chengxuphd/liar2):

| Veracity Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Pants on Fire** | **90.80%** | 74.92% | **82.10%** | 303 |
| **False** | 71.78% | **85.15%** | 77.89% | 660 |
| **Barely True** | 67.90% | 61.11% | 64.33% | 360 |
| **Half True** | 68.33% | 62.80% | 65.45% | 371 |
| **Mostly True** | 73.23% | 69.39% | 71.26% | 343 |
| **True** | 75.82% | 79.92% | 77.82% | 259 |
| **Overall (Test Set)** | **73.48% Accuracy** | — | **73.14% Macro-F1** | 2,296 |

> **Key Forensic Finding**: Errors predominantly occur between adjacent veracity classes (e.g., *barely-true* confused with *false*), proving that the transformer learns a continuous truthfulness spectrum rather than making arbitrary random predictions.

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/SRUJAN17-MK/TruthLens.git
cd TruthLens
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the TruthLens Web Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🗂️ Project Directory Structure

```text
TruthLens/
├── app.py                             # Interactive Streamlit dashboard (6 tabs)
├── train_and_evaluate.py              # RoBERTa training and forensics evaluation script
├── generate_gradient_graphs.py        # Generates 6-demo gradient probability graphs
├── fake_news.ipynb                    # Jupyter exploration notebook
├── requirements.txt                   # Project Python dependencies
├── run_project.bat                    # One-click Windows launch script
├── liar2_roberta_base_6class_final/   # Fine-tuned model configuration and tokenizer
│   ├── config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── training_args.bin
├── forensics_outputs/                 # Real benchmark evaluation artifacts
│   ├── summary.json
│   ├── test_per_class_metrics.csv
│   ├── validation_per_class_metrics.csv
│   ├── confusion_matrix_test.csv
│   ├── confusion_matrix_validation.csv
│   ├── avg_confidence_per_class.png
│   └── all_6_demos_gradient_graph.png
└── PROJECT_WORKFLOW_DIAGRAMS/         # Professional architecture & workflow diagrams
    ├── system_architecture.png
    ├── main_system_workflow.png
    ├── model_training_workflow.png
    ├── live_news_verification_workflow.png
    └── *.drawio / *.mmd
```

---

## 📜 Citation & References

- Wang, W. Y. (2017). *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection*. ACL 2017.
- Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692.
- LIAR-2 Dataset by Cheng et al. (`chengxuphd/liar2`).
