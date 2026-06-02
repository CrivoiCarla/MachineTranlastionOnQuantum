"""
compare_results.py
==================
Genereaza ploturi comparative: Classical vs Quantum, EN-FR vs EN-RO.

Incarca toate checkpointurile disponibile din folderul checkpoints/ si
produce:
  results/comparison/bleu_comparison.png    - BLEU clasic vs quantum per limba
  results/comparison/loss_en_fr.png         - Loss curves EN-FR (clasic vs quantum)
  results/comparison/loss_en_ro.png         - Loss curves EN-RO (clasic vs quantum)
  results/comparison/summary_table.txt      - Tabel rezumat cu toate metricile

Utilizare:
    python compare_results.py
"""

from __future__ import annotations

from pathlib import Path

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

EXPERIMENTS = [
    ("en_fr",         "quantum"),
    ("en_fr",         "classical"),
    ("en_ro",         "quantum"),
    ("en_ro",         "classical"),
    ("tatoeba_en_ro", "quantum"),
    ("tatoeba_en_ro", "classical"),
]

LANG_LABELS = {
    "en_fr":         "EN→FR (synthetic)",
    "en_ro":         "EN→RO (synthetic)",
    "tatoeba_en_ro": "EN→RO (Tatoeba)",
}
COLORS = {"quantum": "#2196F3", "classical": "#FF9800"}
LINESTYLES = {"quantum": "-", "classical": "--"}


def load_checkpoint(lang: str, model_type: str):
    path = Path(f"checkpoints/{lang}_{model_type}.pt")
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def plot_bleu_comparison(data: dict, out_dir: Path):
    """Bar chart: BLEU classical vs quantum pentru fiecare experiment."""
    all_langs = ["en_fr", "en_ro", "tatoeba_en_ro"]
    available_langs = [l for l in all_langs if any((l, m) in data for m in ["quantum", "classical"])]

    x = np.arange(len(available_langs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(available_langs) * 2.2), 5))

    bleu_quantum = [data.get((l, "quantum"), {}).get("test_bleu", 0) for l in available_langs]
    bleu_classical = [data.get((l, "classical"), {}).get("test_bleu", 0) for l in available_langs]

    bars_q = ax.bar(x - width/2, bleu_quantum, width, label="Quantum (VQC)",
                    color=COLORS["quantum"], alpha=0.85, edgecolor="white")
    bars_c = ax.bar(x + width/2, bleu_classical, width, label="Classical",
                    color=COLORS["classical"], alpha=0.85, edgecolor="white")

    for bar in bars_q:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in bars_c:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("Corpus BLEU Score", fontsize=12)
    ax.set_title("BLEU: Quantum vs Classical\n(test set)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([LANG_LABELS[l] for l in available_langs], fontsize=9, rotation=15, ha="right")
    ax.legend(fontsize=11)
    ax.set_ylim(0, max(max(bleu_quantum + bleu_classical, default=0.1), 0.1) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "bleu_comparison.png", dpi=150)
    plt.close()
    print(f"  OK results/comparison/bleu_comparison.png")


def plot_loss_curves(data: dict, lang: str, out_dir: Path):
    """Loss curves clasic vs quantum pentru o limba."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lang_label = LANG_LABELS[lang]

    for ax, loss_key, title in zip(axes, ["train_loss", "val_loss"], ["Train Loss", "Val Loss"]):
        for model_type in ["quantum", "classical"]:
            ckpt = data.get((lang, model_type))
            if ckpt and ckpt.get("history"):
                vals = ckpt["history"][loss_key]
                epochs = list(range(1, len(vals) + 1))
                ax.plot(epochs, vals,
                        label=f"{model_type.capitalize()}",
                        color=COLORS[model_type],
                        linestyle=LINESTYLES[model_type],
                        linewidth=2)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
        ax.set_title(f"{lang_label} — {title}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Loss Curves: {lang_label} (Quantum vs Classical)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / f"loss_{lang}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  OK results/comparison/loss_{lang}.png")


def plot_overview(data: dict, out_dir: Path):
    """Grid: loss curves pentru toate experimentele disponibile."""
    all_experiments = [
        ("en_fr",         "quantum"),
        ("en_fr",         "classical"),
        ("en_ro",         "quantum"),
        ("en_ro",         "classical"),
        ("tatoeba_en_ro", "quantum"),
        ("tatoeba_en_ro", "classical"),
    ]

    available = [e for e in all_experiments if e in data]
    n = len(available)
    if n == 0:
        return

    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for ax, (lang, mtype) in zip(axes, available):
        ckpt = data[(lang, mtype)]
        title = f"{LANG_LABELS[lang]}  [{mtype}]"
        if ckpt.get("history"):
            h = ckpt["history"]
            epochs = list(range(1, len(h["train_loss"]) + 1))
            ax.plot(epochs, h["train_loss"], label="Train", color="#1565C0", linewidth=1.8)
            ax.plot(epochs, h["val_loss"],   label="Val",   color="#C62828", linewidth=1.8, linestyle="--")
            bleu = ckpt.get("test_bleu")
            if bleu is not None:
                title += f"  BLEU={bleu:.3f}"
        else:
            ax.text(0.5, 0.5, "No history", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Loss", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

    # Ascunde panelele neutilizate
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Quantum MT — Overview toate experimentele", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "overview_all.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  OK results/comparison/overview_all.png")


def generate_summary_table(data: dict, out_dir: Path):
    all_langs = ["en_fr", "en_ro", "tatoeba_en_ro"]
    lines = []
    lines.append("=" * 100)
    lines.append("  QUANTUM MACHINE TRANSLATION — SUMMARY TABLE")
    lines.append("=" * 100)
    lines.append(f"  {'Experiment':<28} {'Model':<12} {'Val Loss':>10} {'BLEU':>8} {'chrF':>8} {'TER':>8} {'ROUGE-L':>9}")
    lines.append("-" * 100)

    for lang in all_langs:
        for mtype in ["quantum", "classical"]:
            ckpt = data.get((lang, mtype))
            if ckpt:
                val_loss = ckpt.get("best_val_loss", float("nan"))
                bleu  = ckpt.get("test_bleu",  float("nan"))
                chrf  = ckpt.get("test_chrf",  float("nan"))
                ter   = ckpt.get("test_ter",   float("nan"))
                rouge = ckpt.get("test_rouge", float("nan"))
                lines.append(
                    f"  {LANG_LABELS[lang]:<28} {mtype:<12} {val_loss:>10.4f}"
                    f" {bleu:>8.4f} {chrf:>8.4f} {ter:>8.4f} {rouge:>9.4f}"
                )
            else:
                lines.append(f"  {LANG_LABELS[lang]:<28} {mtype:<12} {'—':>10} {'—':>8} {'—':>8} {'—':>8} {'—':>9}")

    lines.append("=" * 100)
    lines.append("\n  DELTA: Quantum vs Classical")
    lines.append(f"  {'Experiment':<30} {'BLEU':>10} {'chrF':>8} {'TER':>8} {'ROUGE-L':>9}")
    lines.append("-" * 70)
    for lang in all_langs:
        q = data.get((lang, "quantum"), {})
        c = data.get((lang, "classical"), {})
        if q and c:
            for key, label in [("test_bleu", "BLEU"), ("test_chrf", "chrF"), ("test_rouge", "ROUGE-L")]:
                pass  # computed below
            dbleu  = (q.get("test_bleu",  0) or 0) - (c.get("test_bleu",  0) or 0)
            dchrf  = (q.get("test_chrf",  0) or 0) - (c.get("test_chrf",  0) or 0)
            dter   = (q.get("test_ter",   0) or 0) - (c.get("test_ter",   0) or 0)
            drouge = (q.get("test_rouge", 0) or 0) - (c.get("test_rouge", 0) or 0)
            fmt = lambda v: f"{'+'if v>=0 else ''}{v:.4f}"
            lines.append(
                f"  {LANG_LABELS[lang]:<30} {fmt(dbleu):>10} {fmt(dchrf):>8}"
                f" {fmt(dter):>8} {fmt(drouge):>9}"
            )
    lines.append("  (TER: negativ inseamna quantum mai bun)")
    lines.append("")

    text = "\n".join(lines)
    with open(out_dir / "summary_table.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  OK results/comparison/summary_table.txt")
    print("\n" + text)


def main():
    out_dir = Path("results/comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Incarca toate checkpointurile disponibile
    data = {}
    for lang, mtype in EXPERIMENTS:
        ckpt = load_checkpoint(lang, mtype)
        if ckpt:
            data[(lang, mtype)] = ckpt
            bleu = ckpt.get("test_bleu", "N/A")
            print(f"  Incarcat: {lang}/{mtype}  BLEU={bleu}")
        else:
            print(f"  Lipsa:    checkpoints/{lang}_{mtype}.pt")

    if not data:
        print("\nNu exista checkpointuri. Ruleaza mai intai train.py.")
        return

    print(f"\nGenerez ploturi comparative ({len(data)}/4 experimente disponibile)...\n")

    plot_bleu_comparison(data, out_dir)

    for lang in ["en_fr", "en_ro", "tatoeba_en_ro"]:
        if any((lang, m) in data for m in ["quantum", "classical"]):
            plot_loss_curves(data, lang, out_dir)

    plot_overview(data, out_dir)
    generate_summary_table(data, out_dir)

    print(f"\nToate rezultatele comparative in: results/comparison/")


if __name__ == "__main__":
    main()
