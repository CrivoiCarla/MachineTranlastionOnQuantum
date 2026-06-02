"""
train.py
========
Script de antrenament pentru experimente MT.

Utilizare:
    python train.py --config configs/en_fr_quantum.yaml
    python train.py --config configs/en_fr_classical.yaml
    python train.py --config configs/en_ro_quantum.yaml
    python train.py --config configs/en_ro_classical.yaml
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.data.en_fr import get_dataloaders_en_fr
from src.data.en_ro import get_dataloaders_en_ro
from src.data.tatoeba import get_dataloaders_tatoeba_en_fr, get_dataloaders_tatoeba_en_ro
from src.models.quantum_mt import QuantumMTModel
from src.models.classical_mt import ClassicalMTModel
from src.utils import corpus_bleu, corpus_chrf, corpus_ter, corpus_rouge_l

DATA_LOADERS = {
    "en_fr":           get_dataloaders_en_fr,
    "en_ro":           get_dataloaders_en_ro,
    "tatoeba_en_fr":   get_dataloaders_tatoeba_en_fr,
    "tatoeba_en_ro":   get_dataloaders_tatoeba_en_ro,
}
MODELS = {
    "quantum": QuantumMTModel,
    "classical": ClassicalMTModel,
}


# ── Epoch antrenament ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, teacher_forcing_ratio, clip_grad, device):
    model.train()
    total_loss = 0.0
    for src, src_len, tgt, _ in loader:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()
        output = model(src, src_len, tgt, teacher_forcing_ratio)
        loss = criterion(output.reshape(-1, output.size(-1)), tgt[:, 1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


# ── Epoch validare ────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for src, src_len, tgt, _ in loader:
        src, tgt = src.to(device), tgt.to(device)
        output = model(src, src_len, tgt, teacher_forcing_ratio=0.0)
        loss = criterion(output.reshape(-1, output.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()
    return total_loss / len(loader)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/en_fr_quantum.yaml",
                        help="Calea catre fisierul de configuratie YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    lang = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]
    exp_name = f"{lang}_{model_type}"

    torch.manual_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experiment: {exp_name}  |  Dispozitiv: {device}")

    # ── Date ──────────────────────────────────────────────────────────────────
    get_loaders = DATA_LOADERS[lang]
    train_loader, val_loader, test_loader, src_vocab, tgt_vocab = get_loaders(config)
    print(f"Date  train={len(train_loader.dataset)} | val={len(val_loader.dataset)} | test={len(test_loader.dataset)}")
    print(f"Vocabular  src={len(src_vocab)} | tgt={len(tgt_vocab)}")

    # ── Model ─────────────────────────────────────────────────────────────────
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

    summary = model.param_summary()
    print(f"Parametri  total={summary['total']:,} | quantum={summary['quantum']} | clasici={summary['classical']:,}")
    if model_type == "quantum":
        print(f"Circuit quantum:\n{model.draw_circuit()}\n")

    # ── Antrenament ───────────────────────────────────────────────────────────
    t_cfg = config["training"]
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx)
    optimizer = Adam(model.parameters(), lr=t_cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=t_cfg["patience"], factor=t_cfg["lr_factor"])

    best_val_loss = float("inf")
    checkpoint_path = Path("checkpoints") / f"{exp_name}.pt"
    checkpoint_path.parent.mkdir(exist_ok=True)

    history = {"train_loss": [], "val_loss": []}
    es_patience = t_cfg.get("early_stopping_patience", t_cfg["epochs"])  # fallback = no early stop
    es_counter = 0

    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Val Loss':>8}  {'LR':>8}  {'Timp':>6}")
    print("-" * 50)

    for epoch in range(1, t_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                 t_cfg["teacher_forcing_ratio"], t_cfg["clip_grad"], device)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        print(f"{epoch:6d}  {train_loss:10.4f}  {val_loss:8.4f}  {lr_now:8.5f}  {elapsed:5.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            es_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "config": config,
                "best_val_loss": best_val_loss,
                "history": history,
            }, checkpoint_path)
        else:
            es_counter += 1
            if es_counter >= es_patience:
                print(f"\nEarly stopping la epoch {epoch} (no improvement for {es_patience} epochs).")
                break

    # ── BLEU pe test set ──────────────────────────────────────────────────────
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    refs, hyps = [], []
    with torch.no_grad():
        for src, src_len, tgt, _ in test_loader:
            src = src.to(device)
            gen = model.translate(src, src_len, tgt_vocab.sos_idx, tgt_vocab.eos_idx)
            for i in range(src.size(0)):
                ref_ids = [x for x in tgt[i].tolist() if x not in (tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx)]
                refs.append(tgt_vocab.decode(ref_ids, skip_special=True))
                hyp_ids = gen[i].tolist()
                if tgt_vocab.eos_idx in hyp_ids:
                    hyp_ids = hyp_ids[:hyp_ids.index(tgt_vocab.eos_idx)]
                hyps.append(tgt_vocab.decode(hyp_ids, skip_special=True))
    test_bleu  = corpus_bleu(refs, hyps)
    test_chrf  = corpus_chrf(refs, hyps)
    test_ter   = corpus_ter(refs, hyps)
    test_rouge = corpus_rouge_l(refs, hyps)
    print(f"{'BLEU':<10} {test_bleu:.4f}")
    print(f"{'chrF':<10} {test_chrf:.4f}")
    print(f"{'TER':<10} {test_ter:.4f}  (mai mic = mai bun)")
    print(f"{'ROUGE-L':<10} {test_rouge:.4f}")

    # Salveaza metricile in checkpoint
    ckpt = torch.load(checkpoint_path, weights_only=False)
    ckpt["test_bleu"]  = test_bleu
    ckpt["test_chrf"]  = test_chrf
    ckpt["test_ter"]   = test_ter
    ckpt["test_rouge"] = test_rouge
    torch.save(ckpt, checkpoint_path)

    print(f"\nAntrenament complet. Best val loss: {best_val_loss:.4f} | BLEU: {test_bleu:.4f} | chrF: {test_chrf:.4f} | TER: {test_ter:.4f} | ROUGE-L: {test_rouge:.4f}")
    print(f"Checkpoint salvat la: {checkpoint_path}")


if __name__ == "__main__":
    main()

