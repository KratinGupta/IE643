"""Generate every poster asset into poster/assets/.

Usage (from the repo root):
    python poster/make_figures.py
Needs: matplotlib, pillow, numpy, qrcode, pymupdf.
"""
import io
import json
import zipfile
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "poster" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
REPORT = ROOT / "report-demo-20261025-163051-2cbed862-export-c9df9a52.zip"
TRAINING = ROOT / "actual-training-artifacts (3).zip"
REFERENCE = Path("/workspaces/643-cont/.copilot/uploads/2026-11-22-36c6a418/"
                 "Overfitters_IE643_CourseProject_Poster.pdf")
GITHUB_URL = "https://github.com/IkshitGupta/643-cont"

NAVY, BLUE, GREEN, ORANGE = "#1f3b73", "#2f5fb3", "#2e7d32", "#e08a00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def logos():
    if not REFERENCE.exists():
        print("Reference poster not found; skipping logos")
        return
    doc = fitz.open(REFERENCE)
    (OUT / "iitb_logo.png").write_bytes(doc.extract_image(1)["image"])
    course = Image.open(io.BytesIO(doc.extract_image(27)["image"])).convert("RGB")
    course.crop((200, 170, 824, 630)).save(OUT / "ie643_logo.png")


def box(ax, x, y, w, h, text, face="#eef3fb", edge=NAVY, bold=False, size=11, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=face, ec=edge, lw=2.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color="#111")


def arrow(ax, a, b, color=NAVY):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=color))


def workflow():
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.6, 7.2)
    ax.axis("off")
    w, h = 3.9, 1.25
    xs = (0.3, 5.05, 9.8)
    top = [("ESC-50 audio\n5 household classes\n200 clips (5 s)", True),
           ("Leakage-free split by\nofficial fold\ntrain 2-4 / val 1 / test 5", True),
           ("Baselines: text oracle,\ncascade classifier,\nCLAP zero-shot", False)]
    mid = [("3-class pilot bridge\n(rank 8, MSE only)", False),
           ("Bridge v2, 5 classes\nCLAP 512-d → 77×768\n2 archs × 3 seeds", True),
           ("Evaluation + Diffree edits\n+ Gradio demo (Colab)", False)]
    for i, (text, bold) in enumerate(top):
        box(ax, xs[i], 5.85, w, h, text, bold=bold)
    for i, (text, bold) in enumerate(mid):
        green = i == 1
        box(ax, xs[i], 3.95, w, h, text, bold=bold or green,
            face="#e6f4e7" if green else "#eef3fb", edge=GREEN if green else NAVY)
    for y in (6.47, 4.57):
        arrow(ax, (xs[0] + w, y), (xs[1], y))
        arrow(ax, (xs[1] + w, y), (xs[2], y))
    elbow_y = 5.53
    ax.plot([xs[2] + w / 2, xs[2] + w / 2, xs[0] + w / 2, xs[0] + w / 2],
            [5.85, elbow_y, elbow_y, 5.35], color=NAVY, lw=2.2)
    arrow(ax, (xs[0] + w / 2, 5.4), (xs[0] + w / 2, 5.2))
    # novelty box
    ax.add_patch(FancyBboxPatch((0.3, -0.45), 13.4, 3.75, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fff7e6", ec=ORANGE, lw=2.6, ls="--"))
    ax.text(7.0, 2.95, "NOVELTY ASSESSMENT (this phase)", ha="center", fontsize=15,
            fontweight="bold", color="#b36b00")
    nov = ["N1 Hybrid bridge:\nmix of CLIP class\nprompts + residual",
           "N2 Contrastive\nloss (InfoNCE,\nτ = 0.1, w = 0.5)",
           "N3 Audio augment\n×8 (crop, shift,\ngain, noise)",
           "N4 Regularisation:\nrank 12, dropout,\nweight decay 1e-2"]
    for i, text in enumerate(nov):
        box(ax, 0.55 + i * 3.3, 0.0, 3.0, 2.45, text, face="white", edge=ORANGE, size=13, dashed=True)
    arrow(ax, (xs[1] + w / 2, 3.95), (xs[1] + w / 2, 3.32), color=ORANGE)
    fig.savefig(OUT / "fig2_workflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def training_curve():
    history = json.loads(zipfile.ZipFile(TRAINING).read("bridge-seed-0.history.json"))["history"]
    epochs = [h["epoch"] for h in history]
    with plt.rc_context({"font.size": 15}):
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(epochs, [h["val_alignment"] for h in history], color=BLUE, lw=2.8,
                label="Validation alignment (lower is better)")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalised MSE to CLIP prompt", color=BLUE)
        ax.tick_params(axis="y", colors=BLUE, which="both")
        ax.grid(True, which="major", alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(epochs, [h["val_bridge_retrieval_accuracy"] for h in history], color=ORANGE, lw=2.8,
                 label="Validation retrieval accuracy (higher is better)")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Accuracy", color=ORANGE)
        ax2.tick_params(axis="y", colors=ORANGE)
        ax.set_title("Bridge training curve (3-class pilot)", fontweight="bold")
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=13, framealpha=0.95)
        fig.tight_layout()
        fig.savefig(OUT / "fig_training_curve.png", dpi=400)
        fig.savefig(OUT / "fig_training_curve.pdf")
        plt.close(fig)


def analysis():
    results = json.loads((ROOT / "poster" / "results_5class.json").read_text())
    history = json.loads(zipfile.ZipFile(TRAINING).read("bridge-seed-0.history.json"))["history"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3), gridspec_kw={"width_ratios": [1.5, 1, 1, 1], "wspace": 0.6})
    epochs = [h["epoch"] for h in history]
    ax = axes[0]
    ax.plot(epochs, [h["val_alignment"] for h in history], color=BLUE, lw=2, label="val alignment (↓)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("normalised MSE to CLIP prompt", color=BLUE)
    ax.set_yscale("log")
    ax2 = ax.twinx()
    ax2.plot(epochs, [h["val_bridge_retrieval_accuracy"] for h in history], color=ORANGE, lw=2,
             label="val retrieval acc (↑)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("accuracy", color=ORANGE)
    ax.set_title("Bridge training curve (pilot)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=10)
    short = ["alarm", "keyb.", "toilet", "vacuum", "washer"]
    for ax, (title, cm) in zip(axes[1:], results["confusion_test"].items()):
        cm = np.array(cm)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=8)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > 4 else "black")
        ax.set_xticks(range(5), short, rotation=45)
        ax.set_yticks(range(5), short)
        ax.set_xlabel("predicted")
        ax.set_title(f"{title}\nacc {np.trace(cm) / cm.sum():.3f}", fontsize=12)
    axes[1].set_ylabel("true")
    fig.savefig(OUT / "fig4_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def comparison():
    s = json.loads((ROOT / "poster" / "results_5class.json").read_text())["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = ["CLAP\nzero-shot", "Cascade\nclassifier", "Hybrid\nbridge", "Low-rank\nbridge"]
    acc = [s["clap_test_acc"], s["cascade_test_acc"], s["hybrid"]["test_acc"][0], s["lowrank"]["test_acc"][0]]
    err = [0, 0, s["hybrid"]["test_acc"][1], s["lowrank"]["test_acc"][1]]
    bars = axes[0].bar(names, acc, yerr=err, capsize=5, color=["#9e9e9e", "#7aa6d8", "#f0a030", GREEN])
    axes[0].bar_label(bars, fmt="%.3f", fontsize=12, padding=4)
    axes[0].set_ylim(0.9, 1.03)
    axes[0].set_ylabel("test balanced accuracy")
    axes[0].set_title("Audio → object category (5 classes, 40 test clips)")
    x = np.arange(3)
    val = [0.126, s["hybrid"]["val_align"][0], s["lowrank"]["val_align"][0]]
    test = [0.126, s["hybrid"]["test_align"][0], s["lowrank"]["test_align"][0]]
    axes[1].bar(x[0], 0.126, 0.5, color="#9e9e9e")
    axes[1].text(x[0], 0.129, "0.126", ha="center", fontsize=12)
    for off, vals, errs, color, label in (
            (-0.18, val[1:], [s["hybrid"]["val_align"][1], s["lowrank"]["val_align"][1]], "#7aa6d8", "val"),
            (0.18, test[1:], [s["hybrid"]["test_align"][1], s["lowrank"]["test_align"][1]], GREEN, "test")):
        bars = axes[1].bar(x[1:] + off, vals, 0.34, yerr=errs, capsize=4, color=color, label=label)
        axes[1].bar_label(bars, fmt="%.3f", fontsize=11, padding=3)
    axes[1].set_xticks(x, ["3-class pilot\n(v1, test)", "Hybrid\n(5 cls, 3 seeds)", "Low-rank\n(5 cls, 3 seeds)"])
    axes[1].set_ylabel("alignment (lower = closer to text)")
    axes[1].set_title("Alignment to the oracle CLIP prompt")
    axes[1].set_ylim(0, 0.15)
    axes[1].legend()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def qualitative():
    report = zipfile.ZipFile(REPORT)
    summary = {(r["category"], r["method"]): r for r in json.loads(report.read("generation-summary.json"))}

    def load(path):
        return Image.open(io.BytesIO(report.read(path))).convert("RGB")

    rows = [("clock_alarm", "Alarm-clock sound"), ("vacuum_cleaner", "Vacuum sound"),
            ("washing_machine", "Washing-machine sound")]
    cols = ["Input scene", "Oracle (text prompt)", "Bridge (ours, audio)", "Predicted mask (ours)"]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.2))
    for r, (label, title) in enumerate(rows):
        base = f"results/{label}"
        scene = load(f"{base}/bridge-seed-0/input.png")
        bridge_mask = np.array(load(f"{base}/bridge-seed-0/mask.png"))[..., 0] > 127
        overlay = np.array(scene).astype(float)
        overlay[bridge_mask] = 0.45 * overlay[bridge_mask] + 0.55 * np.array([0, 200, 255])
        images = [scene, load(f"{base}/oracle-seed-0/composited.png"),
                  load(f"{base}/bridge-seed-0/composited.png"), overlay.astype(np.uint8)]
        for c, image in enumerate(images):
            ax = axes[r, c]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=15, fontweight="bold", color=NAVY)
            if c == 2:
                for side in ax.spines.values():
                    side.set_edgecolor(GREEN)
                    side.set_linewidth(4)
            if c in (1, 2):
                method = "oracle" if c == 1 else "bridge"
                ax.set_xlabel(f"mask area {100 * summary[(label, method)]['mask_fraction']:.1f}%", fontsize=12)
        axes[r, 0].set_ylabel(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_qualitative.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def qr():
    image = qrcode.make(GITHUB_URL, box_size=12, border=2)
    image.save(OUT / "qr_github.png")


if __name__ == "__main__":
    logos()
    workflow()
    analysis()
    comparison()
    qualitative()
    qr()
    print("Assets written to", OUT)
