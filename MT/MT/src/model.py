"""
src/model.py
============
Model hibrid clasic-quantum pentru traducere automata.

Arhitectura
-----------
                 Propozitie sursa
                       │
               [Embedding sursa]
                       │
          [Encoder BiGRU  (bidirectional)]
                       │
            stare_finala (batch, 2·H)
                       │
         ┌─────────────────────────────┐
         │   Quantum Transform Layer   │  ← VQC (n_qubits, n_layers)
         │   AngleEmbed + StrongEntang │
         └─────────────────────────────┘
                       │
              [Bridge Linear 2H→H + Tanh]
                       │
             stare_initiala_decoder
                       │
         [Decoder GRU + Atentie Luong]
           (atentie asupra iesirilor encoder)
                       │
            [Linear H → vocab_tgt]
                       │
               Propozitie tinta
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantum_layer import QuantumTransformLayer


# ── Encoder ───────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """BiGRU encoder cu embedding si dropout."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor, src_len: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        src     : (batch, src_len)
        src_len : (batch,)
        returneaza:
            enc_out : (batch, src_len, 2·H)
            hidden  : (2, batch, H)  [forward, backward]
        """
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_len.cpu(), batch_first=True, enforce_sorted=False
        )
        enc_out, hidden = self.rnn(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_out, batch_first=True)
        return enc_out, hidden


# ── Atentie Luong ─────────────────────────────────────────────────────────────
class LuongAttention(nn.Module):
    """
    Atentie generala Luong:
        score(s_t, h_i) = tanh(W·[h_i; s_t]) · v
    """

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int):
        super().__init__()
        self.fc = nn.Linear(enc_dim + dec_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        enc_out: torch.Tensor,           # (batch, seq, enc_dim)
        dec_hidden: torch.Tensor,        # (batch, dec_dim)
        mask: Optional[torch.Tensor],    # (batch, seq) True=padding
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returneaza:
            context : (batch, enc_dim)
            weights : (batch, seq)
        """
        seq_len = enc_out.size(1)
        dec_h = dec_hidden.unsqueeze(1).expand(-1, seq_len, -1)   # (batch, seq, dec_dim)
        energy = torch.tanh(self.fc(torch.cat([enc_out, dec_h], dim=-1)))  # (batch, seq, attn)
        scores = self.v(energy).squeeze(-1)                        # (batch, seq)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)                        # (batch, seq)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # (batch, enc_dim)
        return context, weights


# ── Decoder ───────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """GRU decoder cu atentie. Un pas la un moment dat."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        enc_dim: int,
        attn_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = LuongAttention(enc_dim, hidden_dim, attn_dim)
        self.rnn = nn.GRU(embed_dim + enc_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(
        self,
        dec_input: torch.Tensor,       # (batch,) token curent
        hidden: torch.Tensor,          # (1, batch, hidden_dim)
        enc_out: torch.Tensor,         # (batch, src_seq, enc_dim)
        mask: Optional[torch.Tensor],  # (batch, src_seq)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returneaza:
            logits      : (batch, vocab_size)
            new_hidden  : (1, batch, hidden_dim)
            attn_weights: (batch, src_seq)
        """
        embedded = self.dropout(self.embedding(dec_input)).unsqueeze(1)  # (batch, 1, E)
        context, attn_weights = self.attention(enc_out, hidden.squeeze(0), mask)
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)  # (batch, 1, E+enc)
        output, new_hidden = self.rnn(rnn_input, hidden)                  # (batch, 1, H)
        logits = self.fc_out(output.squeeze(1))                           # (batch, V)
        return logits, new_hidden, attn_weights


# ── Model principal ───────────────────────────────────────────────────────────
class QuantumMTModel(nn.Module):
    """
    Model complet pentru traducere automata cu strat VQC hibrid.

    Fluxul datelor
    --------------
    1. Encoder BiGRU proceseza propozitia sursa.
    2. Starea finala (forward+backward concatenate) trece prin VQC.
    3. Iesirea VQC este proiectata → starea initiala a decoder-ului.
    4. Decoder-ul GRU genereaza token cu token, cu atentie.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        n_qubits: int,
        n_q_layers: int,
        attn_dim: Optional[int] = None,
        dropout: float = 0.1,
        src_pad_idx: int = 0,
    ):
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        enc_dim = hidden_dim * 2   # bidirectional

        self.src_pad_idx = src_pad_idx

        # ── Module clasice ────────────────────────────────────────────────────
        self.encoder = Encoder(src_vocab_size, embed_dim, hidden_dim, dropout)
        self.decoder = Decoder(tgt_vocab_size, embed_dim, hidden_dim, enc_dim, attn_dim, dropout)

        # ── Strat quantum ─────────────────────────────────────────────────────
        # Transforma starea finala a encoder-ului (batch, 2H) in spatiul Hilbert
        self.quantum_layer = QuantumTransformLayer(enc_dim, n_qubits, n_q_layers)

        # ── Bridge encoder→decoder ────────────────────────────────────────────
        # Proiecteaza iesirea VQC (2H) → stare initiala decoder (H)
        self.bridge = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.Tanh(),
        )

    # ── Forward (antrenament cu teacher forcing) ──────────────────────────────
    def forward(
        self,
        src: torch.Tensor,                  # (batch, src_len)
        src_len: torch.Tensor,              # (batch,)
        tgt: torch.Tensor,                  # (batch, tgt_len)  include <sos>
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """
        Returneaza logits de forma (batch, tgt_len-1, tgt_vocab_size).
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc_out.out_features
        device = src.device

        # 1. Encoder
        enc_out, enc_hidden = self.encoder(src, src_len)
        # enc_hidden: (2, batch, H)  → concatenam forward + backward
        final_hidden = torch.cat([enc_hidden[0], enc_hidden[1]], dim=-1)  # (batch, 2H)

        # 2. Strat quantum pe starea comprimata a propozitiei
        q_hidden = self.quantum_layer(final_hidden)         # (batch, 2H)

        # 3. Bridge → stare initiala decoder
        dec_hidden = self.bridge(q_hidden).unsqueeze(0)     # (1, batch, H)

        # 4. Masca de padding pentru atentie
        mask = (src == self.src_pad_idx)                    # (batch, src_len)

        # 5. Decodificare token cu token
        outputs = torch.zeros(batch_size, tgt_len - 1, tgt_vocab_size, device=device)
        dec_input = tgt[:, 0]                               # primul token = <sos>

        for t in range(1, tgt_len):
            logits, dec_hidden, _ = self.decoder.forward_step(dec_input, dec_hidden, enc_out, mask)
            outputs[:, t - 1] = logits
            # Teacher forcing: cu probabilitate tf_ratio folosim tokenul corect
            if torch.rand(1).item() < teacher_forcing_ratio:
                dec_input = tgt[:, t]
            else:
                dec_input = logits.argmax(dim=-1)

        return outputs  # (batch, tgt_len-1, V)

    # ── Inferenta greedy ──────────────────────────────────────────────────────
    @torch.no_grad()
    def translate(
        self,
        src: torch.Tensor,       # (batch, src_len)
        src_len: torch.Tensor,   # (batch,)
        sos_idx: int,
        eos_idx: int,
        max_len: int = 20,
    ) -> torch.Tensor:
        """Greedy decoding. Returneaza (batch, gen_len)."""
        self.eval()
        device = src.device

        enc_out, enc_hidden = self.encoder(src, src_len)
        final_hidden = torch.cat([enc_hidden[0], enc_hidden[1]], dim=-1)
        q_hidden = self.quantum_layer(final_hidden)
        dec_hidden = self.bridge(q_hidden).unsqueeze(0)
        mask = (src == self.src_pad_idx)

        dec_input = torch.full((src.size(0),), sos_idx, dtype=torch.long, device=device)
        generated: list[torch.Tensor] = []

        for _ in range(max_len):
            logits, dec_hidden, _ = self.decoder.forward_step(dec_input, dec_hidden, enc_out, mask)
            dec_input = logits.argmax(dim=-1)
            generated.append(dec_input)
            if (dec_input == eos_idx).all():
                break

        return torch.stack(generated, dim=1)  # (batch, gen_len)

    # ── Sumar parametri ───────────────────────────────────────────────────────
    def param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        quantum = self.quantum_layer.n_quantum_params
        return {"total": total, "quantum": quantum, "classical": total - quantum}
