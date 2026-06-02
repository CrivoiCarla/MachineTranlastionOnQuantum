"""
src/data/en_ro.py
=================
Dataset EN→RO (~218 perechi sistematice).
Traduceri engleza → romana.
"""

from typing import List, Tuple, Dict
from .base import get_dataloaders as _get_dataloaders


def _build_pairs() -> List[Tuple[str, str]]:
    # Subiect → (engleza, romana)
    subjects = [
        ("i", "eu"), ("you", "tu"), ("he", "el"),
        ("she", "ea"), ("we", "noi"), ("they", "ei"),
    ]
    to_be_en = ["am", "are", "is", "is", "are", "are"]
    to_be_ro = ["sunt", "esti", "este", "este", "suntem", "sunt"]

    adjectives = [
        ("happy", "fericit"), ("sad", "trist"), ("tired", "obosit"),
        ("hungry", "flamand"), ("young", "tanar"), ("ready", "gata"),
        ("good", "bun"), ("free", "liber"),
    ]

    # Conjugari: (forma_en, forma_ro) per subiect (eu/tu/el/ea/noi/ei)
    verb_conj: Dict[str, List[Tuple[str, str]]] = {
        "like": [
            ("like", "imi place"), ("like", "iti place"), ("likes", "ii place"),
            ("likes", "ii place"), ("like", "ne place"), ("like", "le place"),
        ],
        "have": [
            ("have", "am"), ("have", "ai"), ("has", "are"),
            ("has", "are"), ("have", "avem"), ("have", "au"),
        ],
        "see": [
            ("see", "vad"), ("see", "vezi"), ("sees", "vede"),
            ("sees", "vede"), ("see", "vedem"), ("see", "vad"),
        ],
        "read": [
            ("read", "citesc"), ("read", "citesti"), ("reads", "citeste"),
            ("reads", "citeste"), ("read", "citim"), ("read", "citesc"),
        ],
        "eat": [
            ("eat", "mananc"), ("eat", "mananci"), ("eats", "mananca"),
            ("eats", "mananca"), ("eat", "mancam"), ("eat", "mananca"),
        ],
    }

    objects = [
        ("a cat", "o pisica"),
        ("a dog", "un caine"),
        ("a book", "o carte"),
        ("music", "muzica"),
        ("water", "apa"),
    ]

    pairs: List[Tuple[str, str]] = []

    # Pattern 1: subiect + to_be + adjectiv (6 × 8 = 48)
    for (s_en, s_ro), be_en, be_ro in zip(subjects, to_be_en, to_be_ro):
        for adj_en, adj_ro in adjectives:
            pairs.append((f"{s_en} {be_en} {adj_en}", f"{s_ro} {be_ro} {adj_ro}"))

    # Pattern 2: subiect + verb + obiect (6 × 5 × 5 = 150)
    for i, (s_en, s_ro) in enumerate(subjects):
        for conjs in verb_conj.values():
            v_en, v_ro = conjs[i]
            for obj_en, obj_ro in objects:
                pairs.append((f"{s_en} {v_en} {obj_en}", f"{s_ro} {v_ro} {obj_ro}"))

    # Pattern 3: propozitii fixe (20)
    fixed = [
        ("the cat is big", "pisica este mare"),
        ("the cat is small", "pisica este mica"),
        ("the dog is happy", "cainele este fericit"),
        ("the book is good", "cartea este buna"),
        ("the school is big", "scoala este mare"),
        ("i go to school", "eu merg la scoala"),
        ("he goes to work", "el merge la munca"),
        ("she comes home", "ea vine acasa"),
        ("we go to bucharest", "noi mergem la bucuresti"),
        ("they live in romania", "ei traiesc in romania"),
        ("i drink water", "eu beau apa"),
        ("she drinks coffee", "ea bea cafea"),
        ("he speaks romanian", "el vorbeste romana"),
        ("we speak english", "noi vorbim engleza"),
        ("i learn romanian", "eu invat romana"),
        ("you learn english", "tu inveti engleza"),
        ("she loves bucharest", "ea iubeste bucurestiul"),
        ("he loves music", "el iubeste muzica"),
        ("we love cats", "noi iubim pisicile"),
        ("they love dogs", "ei iubesc cainii"),
    ]
    pairs.extend(fixed)
    return pairs


PAIRS_EN_RO: List[Tuple[str, str]] = _build_pairs()


def get_dataloaders_en_ro(config: dict):
    """Returneaza DataLoader-uri pentru EN→RO."""
    return _get_dataloaders(PAIRS_EN_RO, config)
