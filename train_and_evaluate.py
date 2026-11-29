import os
import re
import sys
import json
import platform
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/script execution
import matplotlib.pyplot as plt
import seaborn as sns

import datasets
import transformers
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
    pipeline,
)
from torch.utils.data import DataLoader

def main():
    print("=" * 80)
    print("Fake News Detection: 6-Class LIAR2 Training + Forensics")
    print("=" * 80)
    print("Python:", sys.version)
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA Capability:", torch.cuda.get_device_capability(0))
    print("Platform:", platform.platform())
    print("Datasets:", datasets.__version__)
    print("Transformers:", transformers.__version__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Target Device:", device)

    # 0) Reproducibility
    set_seed(42)

    # 1) Load dataset
    print("\n[1/7] Loading 'chengxuphd/liar2' dataset from Hugging Face...")
    ds = load_dataset("chengxuphd/liar2")
    print(ds)

    # 2) 6-class label mapping
    id2label = {
        0: "pants-fire",
        1: "false",
        2: "barely-true",
        3: "half-true",
        4: "mostly-true",
        5: "true",
    }
    label2id = {v: k for k, v in id2label.items()}
    LABELS = list(range(6))
    LABEL_NAMES = [id2label[i] for i in LABELS]

    # 3) Build input text
    USE_JUSTIFICATION = True
    USE_META = True

    def clean_text(x):
        x = "" if x is None else str(x)
        x = x.replace("\r", " ").replace("\n", " ")
        x = re.sub(r"\s+", " ", x).strip()
        return x

    def build_text(ex):
        statement = clean_text(ex.get("statement"))
        justification = clean_text(ex.get("justification"))
        subject = clean_text(ex.get("subject"))
        speaker = clean_text(ex.get("speaker"))
        context = clean_text(ex.get("context"))

        parts = [f"CLAIM: {statement}"]
        if USE_JUSTIFICATION and justification:
            parts.append(f"JUSTIFICATION: {justification}")
        if USE_META:
            if subject:
                parts.append(f"SUBJECT: {subject}")
            if speaker:
                parts.append(f"SPEAKER: {speaker}")
            if context:
                parts.append(f"CONTEXT: {context}")

        y = int(ex["label"])
        return {"text": " [SEP] ".join(parts), "labels": y}

    print("\n[2/7] Preprocessing and structuring text...")
    ds2 = ds.map(build_text)

    # 4) Tokenize
    MODEL_NAME = "roberta-base"
    print(f"\n[3/7] Loading tokenizer: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    MAX_LEN = 256

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)

    ds_tok = ds2.map(tok, batched=True)

    KEEP = {"input_ids", "attention_mask", "labels"}
    ds_trainable = {}
    for split in ["train", "validation", "test"]:
        drop = [c for c in ds_tok[split].column_names if c not in KEEP]
        ds_trainable[split] = ds_tok[split].remove_columns(drop)

    print("Train columns:", ds_trainable["train"].column_names)
    print("Dataset sizes:", {k: len(ds_trainable[k]) for k in ["train", "validation", "test"]})

    # 5) Metrics function for Trainer
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro")
        f1_weighted = f1_score(labels, preds, average="weighted")
        p_c, r_c, f1_c, _ = precision_recall_fscore_support(
            labels, preds, labels=list(range(6)), zero_division=0
        )
        metrics = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
        }
        for i in range(6):
            metrics[f"f1_{id2label[i]}"] = float(f1_c[i])
        return metrics

    # 6) Load base model
    print(f"\n[4/7] Initializing {MODEL_NAME} for 6-class classification...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=6)
    model.config.id2label = id2label
    model.config.label2id = label2id
    model.gradient_checkpointing_enable()

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # 7) TrainingArguments
    per_device_train_bs = 16
    grad_accum = 2  # effective batch size = 32
    epochs = 3

    steps_per_epoch = int(np.ceil(len(ds_trainable["train"]) / per_device_train_bs / grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(0.06 * total_steps)

    CHECKPOINT_DIR = "liar2_roberta_base_6class"
    FINAL_MODEL_DIR = "liar2_roberta_base_6class_final"
    OUT_DIR = "forensics_outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print("Using bf16 acceleration:", use_bf16)

    args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=False,
        bf16=use_bf16,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        per_device_train_batch_size=per_device_train_bs,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=0,
        seed=42,
        data_seed=42,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_trainable["train"],
        eval_dataset=ds_trainable["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 8) Train
    print("\n[5/7] Starting model training (3 epochs, ~1722 steps)...")
    trainer.train()

    print("\n[6/7] Saving final best model...")
    trainer.save_model(FINAL_MODEL_DIR)
    tokenizer.save_pretrained(FINAL_MODEL_DIR)
    print(f"Model saved to '{FINAL_MODEL_DIR}'")

    # 9) Forensics & Evaluations
    print("\n[7/7] Generating forensic evaluations and metrics...")
    model.eval()

    MODEL_COLS = ["input_ids", "attention_mask", "labels"]
    def to_model_only(split):
        d = ds_tok[split].select_columns(["text"] + MODEL_COLS)
        d_model = d.remove_columns(["text"])
        d_model.set_format(type="torch", columns=MODEL_COLS)
        texts = d["text"]
        return d_model, texts

    val_model, val_texts = to_model_only("validation")
    test_model, test_texts = to_model_only("test")

    @torch.no_grad()
    def predict_split(dset_model, texts, batch_size=48):
        dl = DataLoader(dset_model, batch_size=batch_size, shuffle=False, collate_fn=data_collator)
        all_logits = []
        all_labels = []
        for batch in dl:
            labels = batch.pop("labels").cpu().numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits = out.logits.detach().cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels)

        logits = np.concatenate(all_logits, axis=0)
        y_true = np.concatenate(all_labels, axis=0)
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        y_pred = probs.argmax(axis=-1)
        conf = probs.max(axis=-1)
        return logits, probs, y_pred, conf, y_true, texts

    val_logits, val_probs, val_pred, val_conf, val_y, val_txt = predict_split(val_model, val_texts)
    test_logits, test_probs, test_pred, test_conf, test_y, test_txt = predict_split(test_model, test_texts)

    # Summary metrics
    def summary_metrics(y_true, y_pred):
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        }

    val_sum = summary_metrics(val_y, val_pred)
    test_sum = summary_metrics(test_y, test_pred)

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump({"validation": val_sum, "test": test_sum}, f, indent=2)

    # Confusion matrices
    cm_val = confusion_matrix(val_y, val_pred, labels=LABELS)
    cm_test = confusion_matrix(test_y, test_pred, labels=LABELS)
    pd.DataFrame(cm_val, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(os.path.join(OUT_DIR, "confusion_matrix_validation.csv"))
    pd.DataFrame(cm_test, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(os.path.join(OUT_DIR, "confusion_matrix_test.csv"))

    # Per-class metrics
    def per_class_table(y_true, y_pred, split_name):
        p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
        df = pd.DataFrame({
            "label_id": LABELS,
            "label": LABEL_NAMES,
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": s,
        })
        df.to_csv(os.path.join(OUT_DIR, f"{split_name}_per_class_metrics.csv"), index=False)
        return df

    val_pc = per_class_table(val_y, val_pred, "validation")
    test_pc = per_class_table(test_y, test_pred, "test")

    # Top confusion pairs
    def top_confusions(cm, topk=20):
        rows = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] > 0:
                    rows.append((LABEL_NAMES[i], LABEL_NAMES[j], int(cm[i, j])))
        df = pd.DataFrame(rows, columns=["true", "pred", "count"]).sort_values("count", ascending=False).head(topk)
        return df

    top_pairs = top_confusions(cm_val, topk=20)
    top_pairs.to_csv(os.path.join(OUT_DIR, "top_confusion_pairs_validation.csv"), index=False)

    # Confidence diagnostics
    val_df = pd.DataFrame({
        "true_id": val_y,
        "pred_id": val_pred,
        "true_label": [id2label[i] for i in val_y],
        "pred_label": [id2label[i] for i in val_pred],
        "confidence": val_conf,
        "text": val_txt,
    })
    val_df["correct"] = (val_df["true_id"] == val_df["pred_id"])

    conf_stats = (val_df.groupby("true_label")
                  .agg(support=("true_label", "size"),
                       acc=("correct", "mean"),
                       avg_conf=("confidence", "mean"),
                       med_conf=("confidence", "median"))
                  .reset_index()
                  .sort_values("support", ascending=False))
    conf_stats.to_csv(os.path.join(OUT_DIR, "confidence_stats_by_true_class_validation.csv"), index=False)

    hi_wrong = val_df[~val_df["correct"]].sort_values("confidence", ascending=False).head(50)
    hi_wrong.to_csv(os.path.join(OUT_DIR, "high_confidence_wrong_validation.csv"), index=False)

    lo_correct = val_df[val_df["correct"]].sort_values("confidence", ascending=True).head(50)
    lo_correct.to_csv(os.path.join(OUT_DIR, "low_confidence_correct_validation.csv"), index=False)

    # Chart
    plt.figure(figsize=(10, 6))
    sns.barplot(x="true_label", y="avg_conf", data=conf_stats, palette="viridis", hue="true_label", legend=False)
    plt.title("Average Confidence per Class (Validation Set)")
    plt.xlabel("True Label")
    plt.ylabel("Average Confidence")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    chart_path = os.path.join(OUT_DIR, "avg_confidence_per_class.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()

    # Print Summary Tables
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print("\nValidation Metrics:")
    for k, v in val_sum.items():
        print(f"  {k}: {v:.4f}")
    print("\nTest Metrics:")
    for k, v in test_sum.items():
        print(f"  {k}: {v:.4f}")

    print("\nValidation Per-Class Metrics:")
    print(val_pc.to_markdown(index=False))

    print("\nTop 10 Confusion Pairs:")
    print(top_pairs.head(10).to_markdown(index=False))

    print(f"\nAll forensic outputs saved in '{OUT_DIR}/'")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()
