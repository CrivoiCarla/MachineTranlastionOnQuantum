"""
src/utils.py
============
Utilitare: BLEU score, salvare/incarcare checkpoint, afisare.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List


# ── BLEU ──────────────────────────────────────────────────────────────────────
def _ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """BLEU la nivel de propozitie (fara smoothing)."""
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()

    if not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = 1.0 if len(hyp_tokens) >= len(ref_tokens) else math.exp(
        1.0 - len(ref_tokens) / max(len(hyp_tokens), 1)
    )

    precisions: List[float] = []
    for n in range(1, min(max_n, len(hyp_tokens)) + 1):
        ref_ng = _ngram_counts(ref_tokens, n)
        hyp_ng = _ngram_counts(hyp_tokens, n)
        clipped = sum(min(cnt, ref_ng[ng]) for ng, cnt in hyp_ng.items())
        total = sum(hyp_ng.values())
        precisions.append(clipped / total if total > 0 else 0.0)

    if any(p == 0.0 for p in precisions):
        return 0.0

    log_avg = sum(math.log(p) for p in precisions) / len(precisions)
    return bp * math.exp(log_avg)


def corpus_bleu(references: List[str], hypotheses: List[str]) -> float:
    """BLEU mediu la nivel de corpus."""
    if not hypotheses:
        return 0.0
    scores = [sentence_bleu(r, h) for r, h in zip(references, hypotheses)]
    return sum(scores) / len(scores)


# ── chrF ──────────────────────────────────────────────────────────────────────
def _char_ngram_counts(text: str, n: int) -> Counter:
    text = text.replace(" ", "")
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def chrf_score(reference: str, hypothesis: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF score (character n-gram F-score). beta=2 pondera mai mult recall-ul."""
    if not hypothesis.strip() or not reference.strip():
        return 0.0
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        ref_ng = _char_ngram_counts(reference, n)
        hyp_ng = _char_ngram_counts(hypothesis, n)
        matched = sum(min(cnt, ref_ng[ng]) for ng, cnt in hyp_ng.items())
        total_hyp = sum(hyp_ng.values())
        total_ref = sum(ref_ng.values())
        precisions.append(matched / total_hyp if total_hyp > 0 else 0.0)
        recalls.append(matched / total_ref if total_ref > 0 else 0.0)
    p = sum(precisions) / len(precisions)
    r = sum(recalls) / len(recalls)
    denom = beta ** 2 * p + r
    return (1 + beta ** 2) * p * r / denom if denom > 0 else 0.0


def corpus_chrf(references: List[str], hypotheses: List[str]) -> float:
    if not hypotheses:
        return 0.0
    return sum(chrf_score(r, h) for r, h in zip(references, hypotheses)) / len(hypotheses)


# ── TER ───────────────────────────────────────────────────────────────────────
def _edit_distance(a: List[str], b: List[str]) -> int:
    """Distanta de editare la nivel de cuvant (fara shifts)."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def ter_score(reference: str, hypothesis: str) -> float:
    """Translation Edit Rate = edit_distance / len(reference). Mai mic = mai bun."""
    ref_tok = reference.split()
    hyp_tok = hypothesis.split()
    if not ref_tok:
        return 0.0 if not hyp_tok else 1.0
    return _edit_distance(ref_tok, hyp_tok) / len(ref_tok)


def corpus_ter(references: List[str], hypotheses: List[str]) -> float:
    if not hypotheses:
        return 0.0
    return sum(ter_score(r, h) for r, h in zip(references, hypotheses)) / len(hypotheses)


# ── ROUGE-L ───────────────────────────────────────────────────────────────────
def _lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(2)]
    for i in range(1, m + 1):
        cur = i % 2
        prev = 1 - cur
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[cur][j] = dp[prev][j - 1] + 1
            else:
                dp[cur][j] = max(dp[prev][j], dp[cur][j - 1])
    return dp[m % 2][n]


def rouge_l(reference: str, hypothesis: str, beta: float = 1.2) -> float:
    """ROUGE-L (LCS-based F-score). beta > 1 pondera recall-ul."""
    ref_tok = reference.split()
    hyp_tok = hypothesis.split()
    if not ref_tok or not hyp_tok:
        return 0.0
    lcs = _lcs_length(ref_tok, hyp_tok)
    p = lcs / len(hyp_tok)
    r = lcs / len(ref_tok)
    denom = beta ** 2 * p + r
    return (1 + beta ** 2) * p * r / denom if denom > 0 else 0.0


def corpus_rouge_l(references: List[str], hypotheses: List[str]) -> float:
    if not hypotheses:
        return 0.0
    return sum(rouge_l(r, h) for r, h in zip(references, hypotheses)) / len(hypotheses)
