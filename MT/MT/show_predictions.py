"""
show_predictions.py
===================
Afiseaza side-by-side: sursa | referinta | predictie | metrici per propozitie.

Utilizare:
    python show_predictions.py --checkpoint checkpoints/tatoeba_en_ro_quantum.pt
    python show_predictions.py --checkpoint checkpoints/en_ro_classical.pt --n 50
    python show_predictions.py --checkpoint checkpoints/tatoeba_en_ro_quantum.pt --split train
    python show_predictions.py --checkpoint checkpoints/tatoeba_en_ro_quantum.pt --min-bleu 0.5
    python show_predictions.py --checkpoint checkpoints/tatoeba_en_ro_quantum.pt --csv out.csv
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
MODELS  = {"quantum": QuantumMTModel, "classical": ClassicalMTModel}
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
            # sursa
            src_ids = src_batch[i].tolist()
            src_ids = [x for x in src_ids if x not in (src_vocab.pad_idx,)]
            src_str = src_vocab.decode(src_ids, skip_special=True)

            # referinta
            ref_ids = tgt_batch[i].tolist()
            ref_ids = [x for x in ref_ids if x not in (tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx)]
            ref_str = tgt_vocab.decode(ref_ids, skip_special=True)

            # predictie
            hyp_ids = gen[i].tolist()
            if tgt_vocab.eos_idx in hyp_ids:
                hyp_ids = hyp_ids[:hyp_ids.index(tgt_vocab.eos_idx)]
            hyp_str = tgt_vocab.decode(hyp_ids, skip_special=True)

            rows.append({
                "src":    src_str,
                "ref":    ref_str,
                "hyp":    hyp_str,
                "bleu":   sentence_bleu(ref_str, hyp_str),
                "chrf":   chrf_score(ref_str, hyp_str),
                "ter":    ter_score(ref_str, hyp_str),
                "rouge_l": rouge_l(ref_str, hyp_str),
            })
    return rows


def print_table(rows, src_lbl, tgt_lbl, n):
    W = 30
    sep = "─" * (W * 3 + 35)
    print(f"\n{sep}")
    print(f"  {'#':<5} {src_lbl:<{W}} {'REF ' + tgt_lbl:<{W}} {'PRED ' + tgt_lbl:<{W}}  BLEU   chrF    TER  ROUGE-L")
    print(sep)
    for idx, r in enumerate(rows[:n], 1):
        print(
            f"  {idx:<5} {r['src'][:W]:<{W}} {r['ref'][:W]:<{W}} {r['hyp'][:W]:<{W}}"
            f"  {r['bleu']:.3f}  {r['chrf']:.3f}  {r['ter']:.3f}  {r['rouge_l']:.3f}"
        )
    print(sep)

    # Sumar
    total = len(rows)
    avg = lambda key: sum(r[key] for r in rows) / total if total else 0
    print(f"\n  Total propozitii: {total}")
    print(f"  {'Metrica':<10} {'Medie':>8}")
    print(f"  {'-'*20}")
    print(f"  {'BLEU':<10} {avg('bleu'):>8.4f}")
    print(f"  {'chrF':<10} {avg('chrf'):>8.4f}")
    print(f"  {'TER':<10} {avg('ter'):>8.4f}  (mai mic = mai bun)")
    print(f"  {'ROUGE-L':<10} {avg('rouge_l'):>8.4f}")


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["src", "ref", "hyp", "bleu", "chrf", "ter", "rouge_l"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSalvat: {path}  ({len(rows)} randuri)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Ex: checkpoints/tatoeba_en_ro_quantum.pt")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test",
                        help="Ce split sa foloseasca (default: test)")
    parser.add_argument("--n", type=int, default=30,
                        help="Cate randuri sa afiseze in terminal (default: 30)")
    parser.add_argument("--min-bleu", type=float, default=None,
                        help="Filtreaza: afiseaza doar propozitii cu BLEU >= valoare")
    parser.add_argument("--max-bleu", type=float, default=None,
                        help="Filtreaza: afiseaza doar propozitii cu BLEU <= valoare")
    parser.add_argument("--csv", default=None,
                        help="Salveaza TOATE rezultatele intr-un CSV (ex: --csv out.csv)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint '{ckpt_path}' nu exista.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config    = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]

    lang       = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]
    src_lbl, tgt_lbl = LANG_LABELS.get(lang, ("SRC", "TGT"))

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

    print(f"Checkpoint: {ckpt_path.name}  |  {lang} / {model_type}  |  split={args.split}  |  device={device}")

    train_loader, val_loader, test_loader, _, _ = DATA_LOADERS[lang](config)
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[args.split]

    rows = collect_predictions(model, loader, src_vocab, tgt_vocab, device)

    # Filtrare optionala
    if args.min_bleu is not None:
        rows = [r for r in rows if r["bleu"] >= args.min_bleu]
    if args.max_bleu is not None:
        rows = [r for r in rows if r["bleu"] <= args.max_bleu]

    print_table(rows, src_lbl, tgt_lbl, args.n)

    if args.csv:
        save_csv(rows, args.csv)


if __name__ == "__main__":
    main()
