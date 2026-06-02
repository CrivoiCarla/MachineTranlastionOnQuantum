"""
src/data/en_fr.py
=================
Dataset EN→FR (~218 perechi sistematice).
"""

from typing import List, Tuple, Dict
from .base import get_dataloaders as _get_dataloaders


def _build_pairs() -> List[Tuple[str, str]]:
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

    for (s_en, s_fr), be_en, be_fr in zip(subjects, to_be_en, to_be_fr):
        for adj_en, adj_fr in adjectives:
            pairs.append((f"{s_en} {be_en} {adj_en}", f"{s_fr} {be_fr} {adj_fr}"))

    for i, (s_en, s_fr) in enumerate(subjects):
        for conjs in verb_conj.values():
            v_en, v_fr = conjs[i]
            for obj_en, obj_fr in objects:
                pairs.append((f"{s_en} {v_en} {obj_en}", f"{s_fr} {v_fr} {obj_fr}"))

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


PAIRS_EN_FR: List[Tuple[str, str]] = _build_pairs()


def get_dataloaders_en_fr(config: dict):
    """Returneaza DataLoader-uri pentru EN→FR."""
    return _get_dataloaders(PAIRS_EN_FR, config)
