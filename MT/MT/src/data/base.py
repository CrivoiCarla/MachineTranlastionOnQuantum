"""
src/data/base.py
================
Vocabular, Dataset si DataLoader generic folosit de toate perechile de limbi.
"""

import random
from typing import List, Tuple, Dict
from collections import Counter
from functools import partial

import torch
from torch.utils.data import Dataset, DataLoader

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK]


class Vocabulary:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.token2idx: Dict[str, int] = {}
        self.idx2token: List[str] = []

    def build(self, sentences: List[str]) -> None:
        counter: Counter = Counter()
        for sent in sentences:
            counter.update(sent.split())
        for tok in SPECIAL_TOKENS:
            self.token2idx[tok] = len(self.idx2token)
            self.idx2token.append(tok)
        for tok, freq in sorted(counter.items()):
            if freq >= self.min_freq and tok not in self.token2idx:
                self.token2idx[tok] = len(self.idx2token)
                self.idx2token.append(tok)

    def encode(self, sentence: str) -> List[int]:
        unk = self.token2idx[UNK]
        return [self.token2idx.get(tok, unk) for tok in sentence.split()]

    def decode(self, indices: List[int], skip_special: bool = True) -> str:
        tokens = []
        for idx in indices:
            if 0 <= idx < len(self.idx2token):
                tok = self.idx2token[idx]
                if skip_special and tok in SPECIAL_TOKENS:
                    continue
                tokens.append(tok)
        return " ".join(tokens)

    def __len__(self) -> int:
        return len(self.idx2token)

    @property
    def pad_idx(self) -> int:
        return self.token2idx[PAD]

    @property
    def sos_idx(self) -> int:
        return self.token2idx[SOS]

    @property
    def eos_idx(self) -> int:
        return self.token2idx[EOS]


class TranslationDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 12,
    ):
        self.samples: List[Tuple[List[int], List[int]]] = []
        for src_sent, tgt_sent in pairs:
            src_ids = src_vocab.encode(src_sent)
            tgt_ids = [tgt_vocab.sos_idx] + tgt_vocab.encode(tgt_sent) + [tgt_vocab.eos_idx]
            if len(src_ids) <= max_len and len(tgt_ids) <= max_len + 2:
                self.samples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src, tgt = self.samples[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def _collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    src_pad: int,
    tgt_pad: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src_seqs, tgt_seqs = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_seqs])
    src_padded = torch.nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=src_pad)
    tgt_padded = torch.nn.utils.rnn.pad_sequence(tgt_seqs, batch_first=True, padding_value=tgt_pad)
    return src_padded, src_lens, tgt_padded, torch.tensor([len(t) for t in tgt_seqs])


def get_dataloaders(pairs: List[Tuple[str, str]], config: dict):
    """Factory generic: primeste perechi si config, returneaza loaders + vocabulare."""
    seed = config["training"]["seed"]
    random.seed(seed)

    data = pairs.copy()
    random.shuffle(data)

    n = len(data)
    n_train = int(n * config["data"]["train_split"])
    n_val = int(n * config["data"]["val_split"])

    train_pairs = data[:n_train]
    val_pairs = data[n_train: n_train + n_val]
    test_pairs = data[n_train + n_val:]

    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    src_vocab.build([p[0] for p in train_pairs])
    tgt_vocab.build([p[1] for p in train_pairs])

    max_len = config["data"]["max_len"]
    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab, max_len)
    val_ds = TranslationDataset(val_pairs, src_vocab, tgt_vocab, max_len)
    test_ds = TranslationDataset(test_pairs, src_vocab, tgt_vocab, max_len)

    collate = partial(_collate_fn, src_pad=src_vocab.pad_idx, tgt_pad=tgt_vocab.pad_idx)
    bs = config["training"]["batch_size"]

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate)

    return train_loader, val_loader, test_loader, src_vocab, tgt_vocab
