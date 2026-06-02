"""
src/models/quantum_mt.py
========================
Model hibrid clasic-quantum pentru traducere automata (VQC in bridge).
"""

from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quantum_layer import QuantumTransformLayer


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_len: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_len.cpu(), batch_first=True, enforce_sorted=False)
        enc_out, hidden = self.rnn(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_out, batch_first=True)
        return enc_out, hidden


class LuongAttention(nn.Module):
    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int):
        super().__init__()
        self.fc = nn.Linear(enc_dim + dec_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_out, dec_hidden, mask):
        seq_len = enc_out.size(1)
        dec_h = dec_hidden.unsqueeze(1).expand(-1, seq_len, -1)
        energy = torch.tanh(self.fc(torch.cat([enc_out, dec_h], dim=-1)))
        scores = self.v(energy).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, enc_dim: int, attn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = LuongAttention(enc_dim, hidden_dim, attn_dim)
        self.rnn = nn.GRU(embed_dim + enc_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(self, dec_input, hidden, enc_out, mask):
        embedded = self.dropout(self.embedding(dec_input)).unsqueeze(1)
        context, attn_weights = self.attention(enc_out, hidden.squeeze(0), mask)
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        output, new_hidden = self.rnn(rnn_input, hidden)
        logits = self.fc_out(output.squeeze(1))
        return logits, new_hidden, attn_weights


class QuantumMTModel(nn.Module):
    """Encoder BiGRU → VQC → Decoder GRU+Attention."""

    MODEL_TYPE = "quantum"

    def __init__(self, src_vocab_size, tgt_vocab_size, embed_dim, hidden_dim,
                 n_qubits, n_q_layers, attn_dim=None, dropout=0.1, src_pad_idx=0):
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        enc_dim = hidden_dim * 2
        self.src_pad_idx = src_pad_idx
        self.encoder = Encoder(src_vocab_size, embed_dim, hidden_dim, dropout)
        self.decoder = Decoder(tgt_vocab_size, embed_dim, hidden_dim, enc_dim, attn_dim, dropout)
        self.quantum_layer = QuantumTransformLayer(enc_dim, n_qubits, n_q_layers)
        self.bridge = nn.Sequential(nn.Linear(enc_dim, hidden_dim), nn.Tanh())

    def forward(self, src, src_len, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc_out.out_features
        device = src.device

        enc_out, enc_hidden = self.encoder(src, src_len)
        final_hidden = torch.cat([enc_hidden[0], enc_hidden[1]], dim=-1)
        q_hidden = self.quantum_layer(final_hidden)
        dec_hidden = self.bridge(q_hidden).unsqueeze(0)
        mask = (src == self.src_pad_idx)

        outputs = torch.zeros(batch_size, tgt_len - 1, tgt_vocab_size, device=device)
        dec_input = tgt[:, 0]
        for t in range(1, tgt_len):
            logits, dec_hidden, _ = self.decoder.forward_step(dec_input, dec_hidden, enc_out, mask)
            outputs[:, t - 1] = logits
            if torch.rand(1).item() < teacher_forcing_ratio:
                dec_input = tgt[:, t]
            else:
                dec_input = logits.argmax(dim=-1)
        return outputs

    @torch.no_grad()
    def translate(self, src, src_len, sos_idx, eos_idx, max_len=20):
        self.eval()
        device = src.device
        enc_out, enc_hidden = self.encoder(src, src_len)
        final_hidden = torch.cat([enc_hidden[0], enc_hidden[1]], dim=-1)
        q_hidden = self.quantum_layer(final_hidden)
        dec_hidden = self.bridge(q_hidden).unsqueeze(0)
        mask = (src == self.src_pad_idx)
        dec_input = torch.full((src.size(0),), sos_idx, dtype=torch.long, device=device)
        generated = []
        for _ in range(max_len):
            logits, dec_hidden, _ = self.decoder.forward_step(dec_input, dec_hidden, enc_out, mask)
            dec_input = logits.argmax(dim=-1)
            generated.append(dec_input)
            if (dec_input == eos_idx).all():
                break
        return torch.stack(generated, dim=1)

    def param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        quantum = self.quantum_layer.n_quantum_params
        return {"total": total, "quantum": quantum, "classical": total - quantum}

    def draw_circuit(self) -> str:
        return self.quantum_layer.draw_circuit()
