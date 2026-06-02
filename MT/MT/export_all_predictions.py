"""
export_all_predictions.py
=========================
Exporta predictiile (src | ref | hyp | metrici) pentru toate checkpointurile
disponibile din checkpoints/ in results/predictions/<name>.csv

Utilizare:
    python export_all_predictions.py
    python export_all_predictions.py --split val
    python export_all_predictions.py --split train
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from src.data.en_fr import get_dataloaders_en_fr
from src.data.en_ro import get_dataloaders_en_ro
from src.data.tatoeba import get_dataloaders_tatoeba_en_ro
from src.models.quantum_mt import QuantumMTModel
from src.models.classical_mt import ClassicalMTModel
from src.utils import sentence_bleu, chrf_score, ter_score, rouge_l

DATA_LOADERS = {
    "en_fr":         get_dataloaders_en_fr,
    "en_ro":         get_dataloaders_en_ro,
    "tatoeba_en_ro": get_dataloaders_tatoeba_en_ro,
}
MODELS = {"quantum": QuantumMTModel, "classical": ClassicalMTModel}
LANG_LABELS = {
    "en_fr":         ("EN", "FR"),
    "en_ro":         ("EN", "RO"),
    "tatoeba_en_ro": ("EN", "RO"),
}


@torch.no_grad()
def collect_predictions(model, loader, src_vocab, tgt_vocab, device):
    model.eval()
    rows = []
    for src_batch, src_len, tgt_batch, _ in loader:
        src_batch = src_batch.to(device)
        gen = model.translate(src_batch, src_len, tgt_vocab.sos_idx, tgt_vocab.eos_idx)

        for i in range(src_batch.size(0)):
            src_ids = [x for x in src_batch[i].tolist() if x != src_vocab.pad_idx]
            src_str = src_vocab.decode(src_ids, skip_special=True)

            ref_ids = [x for x in tgt_batch[i].tolist()
                       if x not in (tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx)]
            ref_str = tgt_vocab.decode(ref_ids, skip_special=True)

            hyp_ids = gen[i].tolist()
            if tgt_vocab.eos_idx in hyp_ids:
                hyp_ids = hyp_ids[:hyp_ids.index(tgt_vocab.eos_idx)]
            hyp_str = tgt_vocab.decode(hyp_ids, skip_special=True)

            rows.append({
                "src":     src_str,
                "ref":     ref_str,
                "hyp":     hyp_str,
                "bleu":    round(sentence_bleu(ref_str, hyp_str), 4),
                "chrf":    round(chrf_score(ref_str, hyp_str), 4),
                "ter":     round(ter_score(ref_str, hyp_str), 4),
                "rouge_l": round(rouge_l(ref_str, hyp_str), 4),
            })
    return rows


def export_checkpoint(ckpt_path: Path, split: str, out_dir: Path, device):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config    = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]

    lang       = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]

    if lang not in DATA_LOADERS:
        print(f"  SKIP {ckpt_path.name}: lang '{lang}' nu e inregistrat in DATA_LOADERS")
        return

    m_cfg      = config["model"]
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

    train_loader, val_loader, test_loader, _, _ = DATA_LOADERS[lang](config)
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]

    rows = collect_predictions(model, loader, src_vocab, tgt_vocab, device)

    out_path = out_dir / f"{ckpt_path.stem}_{split}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["src", "ref", "hyp", "bleu", "chrf", "ter", "rouge_l"])
        writer.writeheader()
        writer.writerows(rows)

    avg = lambda key: sum(r[key] for r in rows) / len(rows) if rows else 0
    print(f"  OK {out_path.name:<45}  {len(rows):>5} randuri"
          f"  BLEU={avg('bleu'):.4f}  chrF={avg('chrf'):.4f}"
          f"  TER={avg('ter'):.4f}  ROUGE-L={avg('rouge_l'):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("results/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(Path("checkpoints").glob("*.pt"))
    if not checkpoints:
        print("Nu exista checkpointuri in checkpoints/")
        return

    print(f"Exportare predictii  split={args.split}  device={device}")
    print(f"Output: {out_dir}/\n")

    for ckpt_path in checkpoints:
        print(f"  Procesez {ckpt_path.name} ...")
        try:
            export_checkpoint(ckpt_path, args.split, out_dir, device)
        except Exception as e:
            print(f"  EROARE {ckpt_path.name}: {e}")

    print(f"\nGata. Toate fisierele CSV in: {out_dir}/")


if __name__ == "__main__":
    main()
