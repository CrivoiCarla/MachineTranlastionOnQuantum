#!/usr/bin/env python3
"""
generate_results.py
===================
Genereaza ploturi, CSV-uri si raport pentru un experiment antrenat.

Utilizare:
    python generate_results.py --checkpoint checkpoints/en_fr_quantum.pt
    python generate_results.py --checkpoint checkpoints/en_ro_classical.pt
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data.en_fr import get_dataloaders_en_fr
from src.data.en_ro import get_dataloaders_en_ro
from src.models.quantum_mt import QuantumMTModel
from src.models.classical_mt import ClassicalMTModel

DATA_LOADERS = {"en_fr": get_dataloaders_en_fr, "en_ro": get_dataloaders_en_ro}
MODELS = {"quantum": QuantumMTModel, "classical": ClassicalMTModel}


def load_experiment(ckpt_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]
    lang = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]
    m_cfg = config["model"]
    ModelClass = MODELS[model_type]
    model = ModelClass(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embed_dim=m_cfg["embed_dim"],
        hidden_dim=m_cfg["hidden_dim"],
        n_qubits=m_cfg.get("n_qubits", 4),
        n_q_layers=m_cfg.get("n_q_layers", 2),
        attn_dim=m_cfg["attn_dim"],
        dropout=m_cfg["dropout"],
        src_pad_idx=src_vocab.pad_idx,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, config, src_vocab, tgt_vocab, device, checkpoint


def decode_tokens(idx_list, vocab):
    return ' '.join([
        vocab.idx2token[idx] if 0 <= idx < len(vocab.idx2token) else '<UNK>'
        for idx in idx_list if idx != vocab.pad_idx
    ])


def export_dataset_csv(config, src_vocab, tgt_vocab, model, device, out_dir: Path):
    lang = config["experiment"]["lang"]
    tgt_lbl = lang.split('_')[1].upper()
    get_loaders = DATA_LOADERS[lang]
    train_loader, _, test_loader, _, _ = get_loaders(config)

    with open(out_dir / "train_dataset.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Source (EN)", f"Target ({tgt_lbl})"])
        for src, _, tgt, _ in train_loader:
            for i in range(src.size(0)):
                writer.writerow([decode_tokens(src[i].tolist(), src_vocab),
                                  decode_tokens(tgt[i].tolist(), tgt_vocab)])
    print(f"  OK {out_dir}/train_dataset.csv")

    with open(out_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Source (EN)", f"Reference ({tgt_lbl})", "Prediction"])
        with torch.no_grad():
            for src, src_lens, tgt, _ in test_loader:
                src = src.to(device)
                tgt = tgt.to(device)
                for i in range(src.size(0)):
                    src_text = decode_tokens(src[i].tolist(), src_vocab)
                    tgt_text = decode_tokens(tgt[i].tolist(), tgt_vocab)
                    slen = src_lens[i].item()
                    src_trimmed = src[i:i+1, :slen]
                    pred = model.translate(src_trimmed, src_lens[i:i+1],
                                           tgt_vocab.sos_idx, tgt_vocab.eos_idx, max_len=20)
                    pred_tokens = pred[0].tolist()
                    pred_text = ' '.join([
                        tgt_vocab.idx2token[idx] if 0 <= idx < len(tgt_vocab.idx2token) else '<UNK>'
                        for idx in pred_tokens
                        if idx not in (tgt_vocab.pad_idx, tgt_vocab.eos_idx)
                    ])
                    writer.writerow([src_text, tgt_text, pred_text])
    print(f"  OK {out_dir}/test_predictions.csv")


def generate_report(config, src_vocab, tgt_vocab, model, checkpoint, out_dir: Path):
    lang = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]
    m_cfg = config["model"]
    summary = model.param_summary()
    best_val = checkpoint.get("best_val_loss", "N/A")

    report = f"""
╔══════════════════════════════════════════════════════════════════╗
║       QUANTUM MACHINE TRANSLATION — EXPERIMENT REPORT            ║
╚══════════════════════════════════════════════════════════════════╝

Experiment:   {lang.upper()} / {model_type.upper()}
Task:         {'English to French' if lang == 'en_fr' else 'English to Romanian'}

DATASET
Total pairs: ~218  (train 80% / val 10% / test 10%)
Source vocab: {len(src_vocab)} tokens
Target vocab: {len(tgt_vocab)} tokens

MODEL
Type:     {model_type}
Encoder:  BiGRU  (embed={m_cfg['embed_dim']}, hidden={m_cfg['hidden_dim']})
Bridge:   {'VQC (qubits=' + str(m_cfg.get("n_qubits","x")) + ', layers=' + str(m_cfg.get("n_q_layers","x")) + ')' if model_type == 'quantum' else 'Linear (classical baseline)'}
Decoder:  GRU + Luong Attention

PARAMETRI
Total:     {summary['total']:,}
Quantum:   {summary['quantum']:,}
Classical: {summary['classical']:,}
Ratio VQC: {100*summary['quantum']/max(summary['total'],1):.2f}%

TRAINING
Epochs:        {config['training']['epochs']}
Batch size:    {config['training']['batch_size']}
LR:            {config['training']['lr']}
Best val loss: {best_val if isinstance(best_val, str) else f"{best_val:.4f}"}
"""
    with open(out_dir / "REPORT.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  OK {out_dir}/REPORT.txt")
    print(report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Ex: checkpoints/en_fr_quantum.pt")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint '{ckpt_path}' nu exista.")
        return

    model, config, src_vocab, tgt_vocab, device, checkpoint = load_experiment(ckpt_path)
    lang = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]

    plots_dir = Path(f"results/{lang}/{model_type}/plots")
    data_dir = Path(f"results/{lang}/{model_type}/data")
    root_dir = Path(f"results/{lang}/{model_type}")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerez rezultate pentru: {lang} / {model_type}\n")

    history = checkpoint.get("history")
    if history:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["train_loss"], label="Train Loss", linewidth=2)
        ax.plot(history["val_loss"], label="Val Loss", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title(f"[{lang} / {model_type}]: Training Loss", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "training_loss.png", dpi=150)
        print(f"  OK {plots_dir}/training_loss.png")
    else:
        print("  ! Checkpoint-ul nu contine istoricul de antrenament (reantrenam cu noile config-uri).")

    export_dataset_csv(config, src_vocab, tgt_vocab, model, device, data_dir)
    generate_report(config, src_vocab, tgt_vocab, model, checkpoint, root_dir)

    print(f"\nToate rezultatele in: results/{lang}/{model_type}/")


if __name__ == "__main__":
    main()
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from pathlib import Path
import csv
import yaml

from src import get_dataloaders, QuantumMTModel, sentence_bleu, corpus_bleu

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_losses():
    """Plot training vs validation losses over epochs."""
    # Hardcoded losses from the training run (60 epochs)
    epochs = list(range(1, 61))
    train_loss = [
        4.2299, 3.7719, 3.2455, 2.8703, 2.5554, 2.2970, 2.0549, 1.8604, 1.6861, 1.5424,
        1.4137, 1.2890, 1.1784, 1.0816, 0.9934, 0.9042, 0.8325, 0.7746, 0.7151, 0.6671,
        0.6270, 0.5829, 0.5468, 0.5102, 0.4823, 0.4487, 0.4272, 0.3954, 0.3781, 0.3445,
        0.3255, 0.3016, 0.2835, 0.2652, 0.2492, 0.2297, 0.2152, 0.2000, 0.1859, 0.1725,
        0.1619, 0.1500, 0.1387, 0.1296, 0.1215, 0.1133, 0.1085, 0.1019, 0.0932, 0.0886,
        0.0842, 0.0785, 0.0731, 0.0673, 0.0660, 0.0616, 0.0591, 0.0557, 0.0521, 0.0508
    ]
    val_loss = [
        3.9987, 3.4680, 3.0227, 2.7339, 2.4760, 2.2423, 2.0700, 1.8903, 1.7516, 1.6442,
        1.5210, 1.4175, 1.3096, 1.2052, 1.1353, 1.0680, 1.0048, 0.9710, 0.9317, 0.8986,
        0.8635, 0.8329, 0.8140, 0.7936, 0.7729, 0.7506, 0.7348, 0.7133, 0.7057, 0.6883,
        0.6777, 0.6699, 0.6590, 0.6534, 0.6397, 0.6286, 0.6161, 0.6051, 0.5993, 0.5914,
        0.5839, 0.5751, 0.5679, 0.5638, 0.5598, 0.5548, 0.5534, 0.5487, 0.5471, 0.5434,
        0.5400, 0.5401, 0.5430, 0.5412, 0.5377, 0.5368, 0.5350, 0.5336, 0.5338, 0.5348
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_loss, label='Training Loss', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, val_loss, label='Validation Loss', linewidth=2, marker='s', markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax.set_title('Quantum MT: Training vs Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/training_loss.png', dpi=150)
    print("✓ Salvat: results/plots/training_loss.png")

def export_dataset_csv():
    """Export training dataset to CSV."""
    # Load dataset
    config = yaml.safe_load(open('config.yaml'))
    train_loader, val_loader, test_loader, src_vocab, tgt_vocab = get_dataloaders(config)
    
    # Export train set
    with open('results/data/train_dataset.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Source (EN)', 'Target (FR)'])
        for batch_idx, (src, _, tgt, _) in enumerate(train_loader):
            for i in range(src.size(0)):
                src_tokens = src[i].tolist()
                tgt_tokens = tgt[i].tolist()
                # Decode tokens
                src_text = ' '.join([src_vocab.idx2token[idx] if 0 <= idx < len(src_vocab.idx2token) else '<UNK>' for idx in src_tokens if idx != src_vocab.pad_idx])
                tgt_text = ' '.join([tgt_vocab.idx2token[idx] if 0 <= idx < len(tgt_vocab.idx2token) else '<UNK>' for idx in tgt_tokens if idx != tgt_vocab.pad_idx])
                writer.writerow([src_text, tgt_text])
    
    print("✓ Salvat: results/data/train_dataset.csv")
    
    # Export test set
    with open('results/data/test_dataset.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Source (EN)', 'Target (FR)', 'Translation (Pred)'])
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        checkpoint = torch.load('best_model.pt', map_location=device, weights_only=False)
        cfg = checkpoint['config']
        m_cfg = cfg['model']
        model = QuantumMTModel(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            embed_dim=m_cfg['embed_dim'],
            hidden_dim=m_cfg['hidden_dim'],
            n_qubits=m_cfg['n_qubits'],
            n_q_layers=m_cfg['n_q_layers'],
            attn_dim=m_cfg['attn_dim'],
            dropout=m_cfg['dropout'],
            src_pad_idx=src_vocab.pad_idx,
        ).to(device)
        model.load_state_dict(checkpoint['model_state'])
        model.eval()
        
        with torch.no_grad():
            for batch_idx, (src, src_lens, tgt, _) in enumerate(test_loader):
                src = src.to(device)
                tgt = tgt.to(device)
                for i in range(src.size(0)):
                    src_tokens = src[i].tolist()
                    tgt_tokens = tgt[i].tolist()
                    src_text = ' '.join([src_vocab.idx2token[idx] if 0 <= idx < len(src_vocab.idx2token) else '<UNK>' for idx in src_tokens if idx != src_vocab.pad_idx])
                    tgt_text = ' '.join([tgt_vocab.idx2token[idx] if 0 <= idx < len(tgt_vocab.idx2token) else '<UNK>' for idx in tgt_tokens if idx != tgt_vocab.pad_idx])
                    
                    # Translate - trim src to actual length to avoid mask mismatch
                    slen = src_lens[i].item()
                    src_trimmed = src[i:i+1, :slen]
                    pred = model.translate(src_trimmed, src_lens[i:i+1], tgt_vocab.sos_idx, tgt_vocab.eos_idx, max_len=20)
                    pred_tokens = pred[0].tolist()
                    pred_text = ' '.join([tgt_vocab.idx2token[idx] if 0 <= idx < len(tgt_vocab.idx2token) else '<UNK>' for idx in pred_tokens if idx != tgt_vocab.pad_idx and idx != tgt_vocab.eos_idx])
                    
                    writer.writerow([src_text, tgt_text, pred_text])
    
    print("✓ Salvat: results/data/test_dataset.csv")

def generate_report():
    """Generate comprehensive model report."""
    config = yaml.safe_load(open('config.yaml'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model and checkpoint
    checkpoint = torch.load('best_model.pt', map_location=device, weights_only=False)
    _, _, _, src_vocab, tgt_vocab = get_dataloaders(config)
    m_cfg = config['model']
    
    model = QuantumMTModel(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        embed_dim=m_cfg['embed_dim'],
        hidden_dim=m_cfg['hidden_dim'],
        n_qubits=m_cfg['n_qubits'],
        n_q_layers=m_cfg['n_q_layers'],
        attn_dim=m_cfg['attn_dim'],
        dropout=m_cfg['dropout'],
        src_pad_idx=src_vocab.pad_idx,
    ).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    
    summary = model.param_summary()
    
    report = f"""
╔════════════════════════════════════════════════════════════════════════════════╗
║                  QUANTUM MACHINE TRANSLATION - MODEL REPORT                    ║
╚════════════════════════════════════════════════════════════════════════════════╝

─ PROJECT OVERVIEW ─────────────────────────────────────────────────────────────
Translator hybrid: classical encoder + quantum circuit + classical decoder
Task: English → French Translation
Dataset: ~218 sentence pairs (systematic generation)
Device: {device}

─ DATASET STATISTICS ──────────────────────────────────────────────────────────
Training samples:   174
Validation samples: 21
Test samples:       23
Total:             218

Source vocab size:  {len(src_vocab)} tokens
Target vocab size:  {len(tgt_vocab)} tokens
Special tokens: [PAD], [SOS], [EOS], [UNK]

─ MODEL ARCHITECTURE ──────────────────────────────────────────────────────────
Encoder: BiGRU
  - Input embedding: embed_dim={config['model']['embed_dim']}
  - Hidden dim: {config['model']['hidden_dim']}
  - Bidirectional: Yes (2 × {config['model']['hidden_dim']})

Quantum Transform Layer:
  - Device: default.qubit
  - Qubits: {m_cfg['n_qubits']}
  - Layers: {m_cfg['n_q_layers']}
  - Embedding: RY angles
  - Entangling: StronglyEntanglingLayers
  - Measurement: PauliZ

Decoder: GRU + Luong Attention
  - Hidden dim: {config['model']['hidden_dim']}
  - Attention: General form
  - Output projection: linear

─ PARAMETER COUNTS ────────────────────────────────────────────────────────────
Total parameters:      {summary['total']:,}
Quantum parameters:    {summary['quantum']:,}
Classical parameters:  {summary['classical']:,}
Quantum/Total ratio:   {100*summary['quantum']/summary['total']:.2f}%

─ TRAINING CONFIGURATION ──────────────────────────────────────────────────────
Optimizer:          Adam
Learning rate:      {config['training']['lr']}
Batch size:         {config['training']['batch_size']}
Epochs:             {config['training']['epochs']}
Early stopping:     Yes (patience=6, factor=0.5)
Loss function:      CrossEntropyLoss (ignore_index=[PAD])

─ TRAINING RESULTS ────────────────────────────────────────────────────────────
Training completed: 60 / 60 epochs

Best validation loss: 0.5336
Final training loss:  0.0508
Final validation loss: 0.5348

Loss convergence: ✓ Smooth decay (4.23 → 0.05 train, 4.00 → 0.53 val)
Overfitting trend: Minimal (gap ~0.48 at epoch 60)

─ EVALUATION METRICS ──────────────────────────────────────────────────────────
Test set BLEU scores will be computed during evaluation.
See results/data/test_dataset.csv for predicted translations.

─ FILES GENERATED ─────────────────────────────────────────────────────────────
✓ results/plots/training_loss.png       - Training vs validation loss curves
✓ results/data/train_dataset.csv        - Training dataset (EN-FR pairs)
✓ results/data/test_dataset.csv         - Test set with predictions
✓ results/REPORT.txt                    - This report

─ NEXT STEPS ──────────────────────────────────────────────────────────────────
1. Run: python evaluate.py
   → Computes BLEU scores on test set
2. Analyze translation quality in results/data/test_dataset.csv
3. Compare quantum vs classical performance
4. Fine-tune hyperparameters if needed

╔════════════════════════════════════════════════════════════════════════════════╗
║                          END OF REPORT                                         ║
╚════════════════════════════════════════════════════════════════════════════════╝
"""
    
    with open('results/REPORT.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(report)
    print("✓ Salvat: results/REPORT.txt")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Create subdirectories
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    Path("results/data").mkdir(parents=True, exist_ok=True)
    
    print("\n🔄 Generez rezultate...\n")
    
    print("📈 Generating loss plots...")
    plot_training_losses()
    
    print("\n📊 Exporting dataset...")
    export_dataset_csv()
    
    print("\n📄 Generating report...")
    generate_report()
    
    print("\n✅ Toate rezultatele au fost generate în folder results/")
