"""
src/data.py
===========
Dataset EN→FR cu propozitii simple generate sistematic.
Contine ~218 perechi acoperind pattern-uri de baza ale limbii.
"""

import random
from typing import List, Tuple, Dict
from collections import Counter
from functools import partial

import torch
from torch.utils.data import Dataset, DataLoader

# ── Token-uri speciale ────────────────────────────────────────────────────────
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK]


# ── Generare dataset ──────────────────────────────────────────────────────────
def _build_pairs() -> List[Tuple[str, str]]:
    """Genereaza perechi EN-FR sistematic din reguli de baza."""

    subjects = [
        ("i", "je"), ("you", "tu"), ("he", "il"),
        ("she", "elle"), ("we", "nous"), ("they", "ils"),
    ]
    to_be_en = ["am", "are", "is", "is", "are", "are"]
    to_be_fr = ["suis", "es", "est", "est", "sommes", "sont"]

    adjectives = [
        ("happy", "heureux"), ("sad", "triste"), ("tired", "fatigue"),
        ("hungry", "affame"), ("young", "jeune"), ("ready", "pret"),
        ("good", "bon"), ("free", "libre"),
    ]

    # conjugari verbale indexate dupa subject (i/you/he/she/we/they)
    verb_conj: Dict[str, List[Tuple[str, str]]] = {
        "like": [
            ("like", "aime"), ("like", "aimes"), ("likes", "aime"),
            ("likes", "aime"), ("like", "aimons"), ("like", "aiment"),
        ],
        "have": [
            ("have", "ai"), ("have", "as"), ("has", "a"),
            ("has", "a"), ("have", "avons"), ("have", "ont"),
        ],
        "see": [
            ("see", "vois"), ("see", "vois"), ("sees", "voit"),
            ("sees", "voit"), ("see", "voyons"), ("see", "voient"),
        ],
        "read": [
            ("read", "lis"), ("read", "lis"), ("reads", "lit"),
            ("reads", "lit"), ("read", "lisons"), ("read", "lisent"),
        ],
        "eat": [
            ("eat", "mange"), ("eat", "manges"), ("eats", "mange"),
            ("eats", "mange"), ("eat", "mangeons"), ("eat", "mangent"),
        ],
    }

    objects = [
        ("a cat", "un chat"),
        ("a dog", "un chien"),
        ("a book", "un livre"),
        ("music", "la musique"),
        ("water", "de l eau"),
    ]

    pairs: List[Tuple[str, str]] = []

    # Pattern 1: subiect + to_be + adjectiv  (6 × 8 = 48)
    for (s_en, s_fr), be_en, be_fr in zip(subjects, to_be_en, to_be_fr):
        for adj_en, adj_fr in adjectives:
            pairs.append((f"{s_en} {be_en} {adj_en}", f"{s_fr} {be_fr} {adj_fr}"))

    # Pattern 2: subiect + verb + obiect  (6 × 5 × 5 = 150)
    for i, (s_en, s_fr) in enumerate(subjects):
        for conjs in verb_conj.values():
            v_en, v_fr = conjs[i]
            for obj_en, obj_fr in objects:
                pairs.append((f"{s_en} {v_en} {obj_en}", f"{s_fr} {v_fr} {obj_fr}"))

    # Pattern 3: propozitii fixe cu context mai bogat  (20)
    fixed = [
        ("the cat is big", "le chat est grand"),
        ("the cat is small", "le chat est petit"),
        ("the dog is happy", "le chien est heureux"),
        ("the book is good", "le livre est bon"),
        ("the school is big", "l ecole est grande"),
        ("i go to school", "je vais a l ecole"),
        ("he goes to work", "il va au travail"),
        ("she comes home", "elle rentre a la maison"),
        ("we go to paris", "nous allons a paris"),
        ("they live in france", "ils vivent en france"),
        ("i drink water", "je bois de l eau"),
        ("she drinks coffee", "elle boit du cafe"),
        ("he speaks french", "il parle francais"),
        ("we speak english", "nous parlons anglais"),
        ("i learn french", "j apprends le francais"),
        ("you learn english", "tu apprends l anglais"),
        ("she loves paris", "elle aime paris"),
        ("he loves music", "il aime la musique"),
        ("we love cats", "nous aimons les chats"),
        ("they love dogs", "ils aiment les chiens"),
    ]
    pairs.extend(fixed)

    return pairs


TRANSLATION_PAIRS: List[Tuple[str, str]] = _build_pairs()


# ── Vocabular ─────────────────────────────────────────────────────────────────
class Vocabulary:
    """Vocabular simplu token→index cu token-uri speciale."""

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


# ── Dataset PyTorch ───────────────────────────────────────────────────────────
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


# ── Factory ───────────────────────────────────────────────────────────────────
def get_dataloaders(config: dict):
    """Returneaza DataLoader-uri si vocabularele pentru antrenament."""
    seed = config["training"]["seed"]
    random.seed(seed)

    pairs = TRANSLATION_PAIRS.copy()
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * config["data"]["train_split"])
    n_val = int(n * config["data"]["val_split"])

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]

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
