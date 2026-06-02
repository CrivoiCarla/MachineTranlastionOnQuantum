"""
demo.py
=======
Demonstratie rapida a proiectului fara antrenament.
Afiseaza: dataset, diagrama circuitului, sumar model, forward pass de test.

Utilizare:
    python demo.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
import pennylane as qml

from src.data import TRANSLATION_PAIRS
from src.model import QuantumMTModel
from src.quantum_layer import QuantumTransformLayer


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def main() -> None:
    # ── 1. Dataset ─────────────────────────────────────────────────────────────
    section("1. Dataset EN→FR (primele 10 perechi)")
    for en, fr in TRANSLATION_PAIRS[:10]:
        print(f"  {en:<30}  →  {fr}")
    print(f"\n  Total perechi: {len(TRANSLATION_PAIRS)}")

    # ── 2. Circuitul quantum ───────────────────────────────────────────────────
    section("2. Circuit VQC (4 qubits, 2 straturi StronglyEntangling)")

    n_qubits, n_layers = 4, 2
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def demo_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weights_shape = (n_layers, n_qubits, 3)
    w = np.random.uniform(0, 2 * math.pi, weights_shape)
    inp = np.random.uniform(0, math.pi, n_qubits)
    print(qml.draw(demo_circuit)(inp, w))
    print(f"\n  Parametri VQC: {n_layers * n_qubits * 3}  (n_layers × n_qubits × 3)")

    # ── 3. Model sumar ─────────────────────────────────────────────────────────
    section("3. Sumar model QuantumMT")

    model = QuantumMTModel(
        src_vocab_size=150,
        tgt_vocab_size=150,
        embed_dim=32,
        hidden_dim=64,
        n_qubits=4,
        n_q_layers=2,
    )
    s = model.param_summary()
    print(f"  Parametri totali   : {s['total']:,}")
    print(f"  Parametri quantum  : {s['quantum']}")
    print(f"  Parametri clasici  : {s['classical']:,}")

    print("\n  Componente principale:")
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        print(f"    {name:<20} {n_params:>8,} param")

    # ── 4. Forward pass de test ────────────────────────────────────────────────
    section("4. Forward pass de test (batch=2, src_len=5, tgt_len=6)")

    src = torch.randint(4, 150, (2, 5))          # 0-3 = tokeni speciali, evitam
    src_len = torch.tensor([5, 4])
    tgt = torch.randint(4, 150, (2, 6))
    tgt[:, 0] = 1                                 # token <sos>

    model.eval()
    with torch.no_grad():
        out = model(src, src_len, tgt, teacher_forcing_ratio=0.0)
    print(f"  Input  src.shape = {list(src.shape)}")
    print(f"  Input  tgt.shape = {list(tgt.shape)}")
    print(f"  Output shape     = {list(out.shape)}  (batch, tgt_len-1, vocab)")

    # ── 5. Instructiuni ────────────────────────────────────────────────────────
    section("5. Urmatorii pasi")
    print("  Instaleaza dependentele:")
    print("    pip install -r requirements.txt\n")
    print("  Antreneaza modelul (~3-8 min pe CPU):")
    print("    python train.py\n")
    print("  Evalueaza si testeaza traduceri:")
    print("    python evaluate.py")
    print('    python evaluate.py --sentence "i like music"')


if __name__ == "__main__":
    main()
