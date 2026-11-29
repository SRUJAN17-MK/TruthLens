"""
Generate a 2x3 grid of gradient probability distribution graphs for all 6 CURATED_DEMOS.
Saves to: forensics_outputs/all_6_demos_gradient_graph.png
"""
import os, re, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from transformers import pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "liar2_roberta_base_6class_final")
OUT_DIR   = os.path.join(BASE_DIR, "forensics_outputs")

CLASS_ORDER = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
CLASS_TITLES = ["Pants on Fire", "False", "Barely True", "Half True", "Mostly True", "True"]

GRADIENT_COLORS = [
    "#d90429",  # pants-fire  — deep red
    "#ef233c",  # false       — bright red
    "#f77f00",  # barely-true — orange
    "#fcbf49",  # half-true   — amber
    "#80b918",  # mostly-true — yellow-green
    "#2b9348",  # true        — green
]

LABEL_METADATA = {
    "pants-fire": {"title": "Pants on Fire", "color": "#d90429", "icon": "🔥"},
    "false":      {"title": "False",          "color": "#ef233c", "icon": "❌"},
    "barely-true":{"title": "Barely True",    "color": "#f77f00", "icon": "⚠️"},
    "half-true":  {"title": "Half True",      "color": "#fcbf49", "icon": "⚖️"},
    "mostly-true":{"title": "Mostly True",    "color": "#80b918", "icon": "🔍"},
    "true":       {"title": "True",           "color": "#2b9348", "icon": "✅"},
}

CURATED_DEMOS = [
    {"id": "demo_pf", "target_label": "pants-fire",
     "title": "Pants on Fire Demo: Social Media Fabrication",
     "statement": "Say Joe Biden is a pedophile.",
     "speaker": "Facebook Posts", "subject": "facebook fact-checks", "context": "viral Facebook posts",
     "justification": "Social media users claim that Biden is a pedophile. There is zero evidence — no accusations, testimonies, arrests or investigations — that gives this claim any credibility. Supposed photos are doctored or taken out of context. We rate this Pants on Fire."},
    {"id": "demo_f", "target_label": "false",
     "title": "False Demo: Doctored Photographic Evidence",
     "statement": "A photo shows President Joe Biden and Ukrainian President Volodymyr Zelenskyy holding hands.",
     "speaker": "Viral Image", "subject": "ukraine;foreign policy", "context": "an Instagram post",
     "justification": "An Instagram post sharing the image was flagged as disinformation. Biden announced military aid on the trip, but the image, taken for The New York Times by Daniel Berehulak, was deliberately altered. We rate claims the photo is authentic False."},
    {"id": "demo_bt", "target_label": "barely-true",
     "title": "Barely True Demo: Distorted Education Policy",
     "statement": "The plan for reforming Cleveland schools lacks any data or methods proven to raise student achievement.",
     "speaker": "Ohio Federation of Teachers", "subject": "education;schools", "context": "a news release",
     "justification": "The statement claims it 'lacks any' data, but elements like teacher merit pay and extended days have shown positive trends elsewhere. While definitive proof is lacking for this exact proposal, claiming there is no data ignores key evidence."},
    {"id": "demo_ht", "target_label": "half-true",
     "title": "Half True Demo: Cherry-Picked Healthcare Premiums",
     "statement": "Under the American Health Care Act, premiums are expected to drop significantly.",
     "speaker": "Ted Budd", "subject": "health care;congress", "context": "a press release",
     "justification": "National projections estimated an average 10% decline a decade later, but individual states would see spikes, deductibles could rise, and older or lower-income enrollees would face significantly higher net expenses."},
    {"id": "demo_mt", "target_label": "mostly-true",
     "title": "Mostly True Demo: Crime Trend Analysis",
     "statement": "There have been at least 100 shootings each year Angel Taveras has been mayor of Providence.",
     "speaker": "Leadership PAC", "subject": "crime;public safety;guns", "context": "a campaign mailing",
     "justification": "Official police statistics confirm annual tallies of 108, 105, and 100 shootings during his first three years. However, the statement leaves out that the overall trend was steadily declining from the 2011 peak."},
    {"id": "demo_t", "target_label": "true",
     "title": "True Demo: Universal Background Checks Polling",
     "statement": '90 percent of Americans "support universal background checks" for gun purchases.',
     "speaker": "Barack Obama", "subject": "guns;polling", "context": "a speech on gun violence in the White House",
     "justification": "Multiple independent nationwide polls including Quinnipiac, Pew Research, and Gallup consistently found between 88% and 92% of registered voters across all political parties support universal background checks."},
]

def clean_text(x):
    x = "" if x is None else str(x)
    x = x.replace("\r", " ").replace("\n", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x

def format_input(demo):
    parts = [f"CLAIM: {clean_text(demo['statement'])}"]
    if demo.get("justification"): parts.append(f"JUSTIFICATION: {clean_text(demo['justification'])}")
    if demo.get("subject"):       parts.append(f"SUBJECT: {clean_text(demo['subject'])}")
    if demo.get("speaker"):       parts.append(f"SPEAKER: {clean_text(demo['speaker'])}")
    if demo.get("context"):       parts.append(f"CONTEXT: {clean_text(demo['context'])}")
    return " [SEP] ".join(parts)

def run_inference(clf, demo):
    text = format_input(demo)
    raw = clf(text)[0]
    scores = {item["label"]: item["score"] for item in raw}
    return scores

def make_gradient_bar(ax, x, y_top, width, bar_height, color_hex, alpha=1.0):
    """Draw a vertical gradient bar using imshow inside a custom bbox."""
    grad = np.linspace(0.4, 1.0, 256).reshape(256, 1)
    r, g, b = tuple(int(color_hex.lstrip("#")[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    rgba = np.zeros((256, 1, 4))
    rgba[:, :, 0] = r * grad
    rgba[:, :, 1] = g * grad
    rgba[:, :, 2] = b * grad
    rgba[:, :, 3] = alpha
    ax.imshow(rgba, aspect="auto", extent=[x - width/2, x + width/2, 0, y_top],
              origin="lower", zorder=3)

def plot_demo(ax, demo, scores):
    target = demo["target_label"]
    probs = [scores.get(lbl, 0.0) * 100 for lbl in CLASS_ORDER]
    pred_label = CLASS_ORDER[int(np.argmax(probs))]

    ax.set_facecolor("#0e1117")
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(0, 115)

    bar_width = 0.68
    for i, (lbl, prob, color) in enumerate(zip(CLASS_ORDER, probs, GRADIENT_COLORS)):
        if prob > 0.3:
            make_gradient_bar(ax, i, prob, bar_width, prob, color, alpha=0.92)
        # Highlight border for predicted class
        edge_color = "#ffffff" if lbl == pred_label else "#444444"
        edge_lw    = 2.5    if lbl == pred_label else 0.5
        ax.bar(i, prob, width=bar_width, color="none",
               edgecolor=edge_color, linewidth=edge_lw, zorder=4)
        ax.text(i, prob + 2.5, f"{prob:.1f}%", ha="center", va="bottom",
                fontsize=7.5, color="#eeeeee", fontweight="bold", zorder=5)

    # X-axis labels
    short_names = ["PF", "F", "BT", "HT", "MT", "T"]
    ax.set_xticks(range(6))
    ax.set_xticklabels(short_names, fontsize=9, color="#cccccc")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7, color="#888888")
    ax.tick_params(axis="both", which="both", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")

    # Title
    is_match = pred_label == target
    match_tag = "[CORRECT]" if is_match else "[DIFFERS]"
    match_color = "#38b000" if is_match else "#ff4d6d"
    pred_meta = LABEL_METADATA[pred_label]
    tgt_meta  = LABEL_METADATA[target]

    ax.set_title(
        f"{demo['title']}",
        fontsize=9.5, color="#ffffff", fontweight="bold", pad=4
    )

    # Ground truth & prediction annotation at bottom
    conf = max(probs)
    ax.text(2.5, -18,
            f"True: {tgt_meta['title']} | Pred: {pred_meta['title']} ({conf:.1f}%) {match_tag}",
            ha="center", va="center", fontsize=8,
            color=match_color, fontweight="bold",
            transform=ax.transData)

def main():
    print("Loading RoBERTa classifier...")
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR,
                   device=device, top_k=None)
    print(f"Model loaded on {'GPU' if device == 0 else 'CPU'}")

    print("Running inference on all 6 demos...")
    all_scores = []
    for demo in CURATED_DEMOS:
        scores = run_inference(clf, demo)
        all_scores.append(scores)
        pred = max(scores, key=scores.get)
        print(f"  {demo['target_label']:12s} → pred={pred:12s}  conf={scores[pred]*100:.1f}%")

    # ---- Build 2×3 figure ----
    fig = plt.figure(figsize=(20, 11), facecolor="#0e1117")
    fig.suptitle(
        "Explainable Fake News Detection — Probability Distribution Across 6 Veracity Classes\n"
        "Fine-tuned RoBERTa-base | LIAR-2 Benchmark | 6 Curated Demo Claims",
        fontsize=14, color="#ffffff", fontweight="bold", y=0.98
    )

    axes = []
    for i in range(6):
        ax = fig.add_subplot(2, 3, i + 1)
        axes.append(ax)

    for ax, demo, scores in zip(axes, CURATED_DEMOS, all_scores):
        plot_demo(ax, demo, scores)

    # Legend
    legend_patches = [
        mpatches.Patch(color=GRADIENT_COLORS[i], label=CLASS_TITLES[i])
        for i in range(6)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=6,
               fontsize=9, facecolor="#1a1a2e", edgecolor="#444",
               labelcolor="#eeeeee", framealpha=0.9,
               bbox_to_anchor=(0.5, 0.01))

    plt.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.10,
                        wspace=0.35, hspace=0.52)

    out_path = os.path.join(OUT_DIR, "all_6_demos_gradient_graph.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0e1117")
    plt.close(fig)
    print(f"\n✅ Saved: {out_path}")

if __name__ == "__main__":
    main()
