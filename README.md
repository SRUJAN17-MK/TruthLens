<div align="center">

<!-- Animated Header Banner -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=1,14,23,31&height=230&section=header&text=TruthLens&fontSize=54&fontAlignY=36&fontColor=ffffff&desc=Explainable%20Fake%20News%20Detection%20%26%20Real-Time%20Live%20News%20Verification&descAlignY=56&descAlign=50&descSize=18" width="100%" alt="TruthLens Header" />

<!-- Animated Typing Effect -->
<a href="https://github.com/SRUJAN17-MK/TruthLens">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=00F5D4&center=true&vCenter=true&width=720&lines=Fine-tuned+RoBERTa-base+NLP+Transformer;6-Class+Fine-Grained+Veracity+Classification;Real-Time+Live+RSS+News+Wire+Verification;Explainable+Probability+Gradients+%26+Forensics;90.8%25+Precision+on+Fabricated+Claims;Trained+with+bfloat16+on+NVIDIA+RTX+3050" alt="Typing SVG" />
</a>

<p align="center">
  <a href="#-key-features"><img src="https://img.shields.io/badge/Status-Production%20Ready-00f5d4?style=for-the-badge&logo=rocket&logoColor=black" alt="Status" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://huggingface.co/transformers/"><img src="https://img.shields.io/badge/🤗%20Transformers-RoBERTa--base-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Dashboard%20v1.30-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://gitdiagram.com/srujan17-mk/truthlens"><img src="https://img.shields.io/badge/Architecture-GitDiagram-7B2CBF?style=for-the-badge&logo=diagram-next&logoColor=white" alt="GitDiagram" /></a>
</p>

---

</div>

## 📌 Overview

**TruthLens** is an AI-driven, research-grade platform designed to detect news misinformation across a nuanced **6-tier veracity spectrum**. 

Unlike binary *“real vs fake”* classifiers, TruthLens models the continuous reality of political journalism: claims are rarely pure truth or pure fiction—they frequently contain half-truths, misleading contexts, or cherry-picked evidence.

Built on a fine-tuned **RoBERTa-base** transformer architecture (125M parameters) trained on the benchmark **LIAR-2** dataset, TruthLens combines:
- **Zero-latency live news wire ingestion** via Google News RSS
- **6-class veracity probability distributions**
- **Proxy explainability & confidence forensics**
- **Interactive research dashboard with Streamlit**

---

## 👥 Project Team

<div align="center">

| Student Name | Registration Number (SRN) | Role / Contributions |
|:---|:---:|:---|
| 👨‍💻 **Srujan Gowda A** | `24SUUBECS2129` | Model Architecture & Hyperparameter Tuning |
| 👨‍💻 **Srujan K R** | `24SUUBECS2130` | Live News Ingestion & RSS Pipeline |
| 👨‍💻 **Srujan M K** | `24SUUBECS2132` | Streamlit Dashboard & Explainability Visualizations |
| 👨‍💻 **Srujan M K** | `24SUUBECS2133` | Model Forensics, Metrics & Confusion Matrix Analysis |
| 👨‍💻 **Srinivas L** | `24SUUBECS2121` | Dataset Preprocessing, BPE Tokenization & Documentation |

</div>

---

## 🧭 Interactive System Architecture

<div align="center">

[![GitDiagram Architecture](assets/system_flow_gitdiagram.png)](https://gitdiagram.com/srujan17-mk/truthlens)

*Click the diagram above to explore the interactive visual component graph at [gitdiagram.com/srujan17-mk/truthlens](https://gitdiagram.com/srujan17-mk/truthlens).*

</div>

---

## 🌟 Key Functional Modules

```mermaid
flowchart LR
    A[📰 Input Sources] --> B[⚙️ Preprocessing & Tokenizer]
    B --> C[🧠 RoBERTa-base Encoder]
    C --> D[🎯 6-Class Classification Head]
    D --> E[📊 Probability Distribution]
    E --> F[📡 Live Feed Verifier]
    E --> G[🔍 Custom Claim Detector]
    E --> H[📈 Forensics & Performance]
```

<details open>
<summary><b>1. 📡 Real-Time Live News Wire Verification</b></summary>

- Fetches breaking headlines across 5 distinct categories: *Top Stories, World, Business, Technology, Science & Health*.
- Supports targeted custom query searches (e.g., *Inflation, AI, Elections*).
- Features **One-Click Batch Verification** to evaluate multiple live headlines simultaneously and generate aggregate veracity distributions.

</details>

<details open>
<summary><b>2. 🧪 6-Class Fine-Grained Veracity Spectrum</b></summary>

TruthLens implements the official PolitiFact / LIAR-2 standard:

| Tier | Veracity Label | Color Code | Forensic Description |
|:---:|:---|:---:|:---|
| 1 | 🔥 **Pants on Fire** | `#d90429` | Blatantly false, fabricated, or ridiculous claim with zero credibility. |
| 2 | ❌ **False** | `#ef233c` | The statement is factually inaccurate. |
| 3 | ⚠️ **Barely True** | `#f77f00` | Contains a grain of truth but omits critical facts that give a completely different impression. |
| 4 | ⚖️ **Half True** | `#fcbf49` | Partially accurate but leaves out important details or takes facts out of context. |
| 5 | 🔍 **Mostly True** | `#80b918` | Accurate overall, but needs minor clarification or additional context. |
| 6 | ✅ **True** | `#2b9348` | Completely accurate and substantiated by verified evidence. |

</details>

<details open>
<summary><b>3. 🔍 Custom Claim Detector with Contextual Inputs</b></summary>

- Accepts arbitrary user input statements with optional contextual signals:
  ```text
  CLAIM: <statement> [SEP] JUSTIFICATION: <evidence> [SEP] SUBJECT: <topic> [SEP] SPEAKER: <source> [SEP] CONTEXT: <venue>
  ```
- Evaluates the joint multi-field representation using RoBERTa's self-attention layers.

</details>

<details open>
<summary><b>4. 📈 Performance Improvement & Accuracy Analysis</b></summary>

- Features a dedicated performance analysis module in the Streamlit UI.
- Transparently highlights the improvement over theoretical random guessing (**16.7%** $\to$ **73.48% Test Accuracy**, a **+56.81% gain**).
- Includes the full test confusion matrix, precision-recall breakdowns, and reliability assessments.

</details>

<details open>
<summary><b>5. 🎨 Explainability & Probability Gradients</b></summary>

- Renders 6-demo gradient probability charts displaying confidence across all classes.
- Explains why the model reached its decision using evidential language cues.

</details>

---

## 📊 Benchmark Metrics & Forensic Results

Evaluated on the official **LIAR-2 Test Set** (2,296 ground-truth claims):

```text
===================================================================================
                       TRUTHLENS PERFORMANCE REPORT (TEST SET)
===================================================================================
Class                Precision    Recall     F1-Score    Support    Visual Bar
-----------------------------------------------------------------------------------
Pants on Fire          90.80%     74.92%      82.10%       303      ██████████ 82.1%
False                  71.78%     85.15%      77.89%       660      █████████░ 77.9%
Barely True            67.90%     61.11%      64.33%       360      ███████░░░ 64.3%
Half True              68.33%     62.80%      65.45%       371      ███████░░░ 65.5%
Mostly True            73.23%     69.39%      71.26%       343      ████████░░ 71.3%
True                   75.82%     79.92%      77.82%       259      █████████░ 77.8%
-----------------------------------------------------------------------------------
Overall Accuracy:      73.48%     Macro-F1:   73.14%      2,296
===================================================================================
```

<div align="center">

### 📉 Probability Distribution Across All 6 Demo Claims
<img src="forensics_outputs/all_6_demos_gradient_graph.png" width="95%" alt="6 Demos Gradient Graph" />

</div>

---

## 📐 Project Workflow Diagrams

High-resolution 16:9 diagrams are available in [`PROJECT_WORKFLOW_DIAGRAMS/`](PROJECT_WORKFLOW_DIAGRAMS/):

| Workflow | Preview | Formats |
|---|:---:|:---|
| **System Architecture** | [Architecture Diagram](PROJECT_WORKFLOW_DIAGRAMS/system_architecture.png) | `.png` · `.drawio` · `.mmd` |
| **Main System Workflow** | [Main Workflow](PROJECT_WORKFLOW_DIAGRAMS/main_system_workflow.png) | `.png` · `.drawio` · `.mmd` |
| **Model Training Workflow** | [Training Pipeline](PROJECT_WORKFLOW_DIAGRAMS/model_training_workflow.png) | `.png` · `.drawio` · `.mmd` |
| **Live News Verification** | [Live Verification](PROJECT_WORKFLOW_DIAGRAMS/live_news_verification_workflow.png) | `.png` · `.drawio` · `.mmd` |

---

## ⚡ Quick Start & Execution

### 1. Clone Repository
```bash
git clone https://github.com/SRUJAN17-MK/TruthLens.git
cd TruthLens
```

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run TruthLens
```bash
# Direct Streamlit launch:
streamlit run app.py

# Or on Windows using one-click script:
run_project.bat
```
Then navigate to **`http://localhost:8501`**.

---

## 🛠️ Tech Stack & Hardware

<p align="left">
  <img src="https://skillicons.dev/icons?i=python,pytorch,git,github,vscode,markdown" alt="Tech Stack" />
</p>

- **Language**: Python 3.12+
- **Deep Learning**: PyTorch 2.6.0 with CUDA 12.4
- **NLP / Transformers**: HuggingFace Transformers 5.24+, Datasets, Tokenizers
- **Hardware Acceleration**: Trained with `bfloat16` mixed precision on NVIDIA GeForce RTX 3050 Laptop GPU
- **Web App**: Streamlit 1.30+
- **Data & Visualization**: Pandas, NumPy, Matplotlib, Seaborn

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=1,14,23,31&height=120&section=footer" width="100%" alt="Footer Banner" />

**TruthLens © 2026** — Developed for Academic Research and Explainable Fact-Checking.

</div>
