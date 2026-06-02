"""
evaluate.py
===========
Evalueaza un model antrenat si afiseaza exemple de traducere + BLEU.

Utilizare:
    python evaluate.py --checkpoint checkpoints/en_fr_quantum.pt
    python evaluate.py --checkpoint checkpoints/en_ro_classical.pt
    python evaluate.py --checkpoint checkpoints/en_fr_quantum.pt --sentence "i am happy"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.en_fr import get_dataloaders_en_fr
from src.data.en_ro import get_dataloaders_en_ro
from src.data.tatoeba import get_dataloaders_tatoeba_en_ro
from src.models.quantum_mt import QuantumMTModel
from src.models.classical_mt import ClassicalMTModel
from src.utils import sentence_bleu, corpus_bleu, chrf_score, corpus_chrf, corpus_ter, corpus_rouge_l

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


def translate_sentence(sentence, model, src_vocab, tgt_vocab, device, max_len=20):
    tokens = src_vocab.encode(sentence)
    src = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)
    src_len = torch.tensor([len(tokens)])
    gen = model.translate(src, src_len, tgt_vocab.sos_idx, tgt_vocab.eos_idx, max_len)
    ids = gen[0].tolist()
    if tgt_vocab.eos_idx in ids:
        ids = ids[: ids.index(tgt_vocab.eos_idx)]
    return tgt_vocab.decode(ids, skip_special=True)


@torch.no_grad()
def evaluate_corpus(model, loader, src_vocab, tgt_vocab, device, max_examples=20):
    model.eval()
    refs, hyps = [], []

    for src, src_len, tgt, _ in loader:
        src = src.to(device)
        gen = model.translate(src, src_len, tgt_vocab.sos_idx, tgt_vocab.eos_idx)

        for i in range(src.size(0)):
            ref_ids = tgt[i].tolist()
            if tgt_vocab.eos_idx in ref_ids:
                ref_ids = ref_ids[: ref_ids.index(tgt_vocab.eos_idx)]
            ref_ids = [x for x in ref_ids if x not in (tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx)]
            ref_str = tgt_vocab.decode(ref_ids, skip_special=True)

            hyp_ids = gen[i].tolist()
            if tgt_vocab.eos_idx in hyp_ids:
                hyp_ids = hyp_ids[: hyp_ids.index(tgt_vocab.eos_idx)]
            hyp_str = tgt_vocab.decode(hyp_ids, skip_special=True)

            refs.append(ref_str)
            hyps.append(hyp_str)

    bleu   = corpus_bleu(refs, hyps)
    chrf   = corpus_chrf(refs, hyps)
    ter    = corpus_ter(refs, hyps)
    rougel = corpus_rouge_l(refs, hyps)

    print(f"\n{'Referinta':<35}  {'Ipoteza generata':<35}  BLEU   chrF  ROUGE-L")
    print("-" * 95)
    for r, h in zip(refs[:max_examples], hyps[:max_examples]):
        b  = sentence_bleu(r, h)
        cf = chrf_score(r, h)
        rl = corpus_rouge_l([r], [h])
        print(f"{r:<35}  {h:<35}  {b:.3f}  {cf:.3f}  {rl:.3f}")
    return bleu, chrf, ter, rougel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Ex: checkpoints/en_fr_quantum.pt")
    parser.add_argument("--sentence", default=None)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint '{ckpt_path}' nu exista. Ruleaza mai intai train.py.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]

    lang = config["experiment"]["lang"]
    model_type = config["experiment"]["model"]
    src_lbl, tgt_lbl = LANG_LABELS.get(lang, ("SRC", "TGT"))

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
    print(f"Experiment: {lang} / {model_type}  |  Dispozitiv: {device}")

    if args.sentence:
        translation = translate_sentence(args.sentence, model, src_vocab, tgt_vocab, device)
        print(f"{src_lbl}: {args.sentence}")
        print(f"{tgt_lbl}: {translation}")
        return

    _, _, test_loader, _, _ = DATA_LOADERS[lang](config)
    bleu, chrf, ter, rougel = evaluate_corpus(model, test_loader, src_vocab, tgt_vocab, device)
    print(f"\n{'Metrica':<12} {'Valoare':>8}")
    print("-" * 22)
    print(f"{'BLEU':<12} {bleu:>8.4f}")
    print(f"{'chrF':<12} {chrf:>8.4f}")
    print(f"{'TER':<12} {ter:>8.4f}  (mai mic = mai bun)")
    print(f"{'ROUGE-L':<12} {rougel:>8.4f}")

    # Demo propozitii predefinite
    demo = {
        "en_fr": [("i am happy", "je suis heureux"), ("she likes cats", "elle aime les chats"),
                  ("we read a book", "nous lisons un livre"), ("he eats water", "il mange de l eau")],
        "en_ro": [("i am happy", "eu sunt fericit"), ("she likes cats", "ea imi place o pisica"),
                  ("we read a book", "noi citim o carte"), ("he eats water", "el mananca apa")],
    }
    print(f"\nExemple demo ({src_lbl}→{tgt_lbl}):")
    print("-" * 60)
    for sent, ref in demo.get(lang, []):
        t = translate_sentence(sent, model, src_vocab, tgt_vocab, device)
        print(f"  {src_lbl}: {sent:<30}  {tgt_lbl}: {t}  (ref: {ref})")


if __name__ == "__main__":
    main()

