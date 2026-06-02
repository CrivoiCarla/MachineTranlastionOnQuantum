"""
src/quantum_layer.py
====================
Strat de transformare quantica (VQC – Variational Quantum Circuit).

Arhitectura:
    x (batch, D)
    → in_proj Linear(D, n_qubits)
    → tanh * pi  (mapare in [-pi, pi])
    → AngleEmbedding  (encodare ca unghiuri RY)
    → StronglyEntanglingLayers  (rotatii + CNOT-uri circulare)
    → PauliZ expval  (masuratori quantice)
    → out_proj Linear(n_qubits, D)
    → LayerNorm(x_original + out)   (conexiune reziduala)

Simularea se face pe CPU cu backend-ul `default.qubit` din PennyLane,
care este optimizat prin vectorizare numpy si suporta backprop PyTorch.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml


class QuantumTransformLayer(nn.Module):
    """
    Strat VQC care transforma un vector clasic prin spatiul Hilbert al n_qubits.

    Parametri
    ---------
    input_dim  : dimensiunea vectorului de intrare
    n_qubits   : numarul de qubits (implicit 4)
    n_layers   : numarul de straturi variational StronglyEntangling (implicit 2)
    """

    def __init__(self, input_dim: int, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.n_qubits = n_qubits

        # Proiectii clasice catre/dinspre spatiul quantic
        self.in_proj = nn.Linear(input_dim, n_qubits)
        self.out_proj = nn.Linear(n_qubits, input_dim)
        self.norm = nn.LayerNorm(input_dim)

        # Initializam proiectia de iesire la zero pentru stabilitate initiala
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # ── Construct quantum circuit ─────────────────────────────────────────
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list:
            # AngleEmbedding: aplica RY(inputs[i]) pe firul i
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            # StronglyEntanglingLayers: rotatii parametrizate + CNOT-uri
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            # Masuratori: valoarea de asteptare <Z> pentru fiecare qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # TorchLayer inregistreaza weights ca nn.Parameter si gestioneaza batching
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(_circuit, weight_shapes)

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parametri
        ---------
        x : Tensor de forma (..., input_dim)

        Returneaza
        ----------
        Tensor de aceeasi forma (..., input_dim)
        """
        original_shape = x.shape
        x_flat = x.reshape(-1, self.input_dim)          # (N, input_dim)

        # Mapare clasica → spatiu quantic (tanh * pi pentru a normaliza in [-pi,pi])
        q_in = torch.tanh(self.in_proj(x_flat)) * math.pi  # (N, n_qubits)

        # Aplicam circuitul variational
        q_out = self.qlayer(q_in)                           # (N, n_qubits)

        # Proiectam inapoi in spatiul clasic
        out = self.out_proj(q_out)                          # (N, input_dim)
        out = out.reshape(original_shape)

        # Conexiune reziduala + normalizare (stabilitate la antrenament)
        return self.norm(x + out)

    # ── Utilitare ─────────────────────────────────────────────────────────────
    @property
    def n_quantum_params(self) -> int:
        """Numarul de parametri antrenabili din circuitul VQC."""
        return self.qlayer.weights.numel()

    def draw_circuit(self) -> str:
        """Afiseaza diagrama circuitului (demonstratie cu input aleator)."""
        dev_draw = qml.device("default.qubit", wires=self.n_qubits)
        weights_np = self.qlayer.weights.detach().cpu().numpy()

        @qml.qnode(dev_draw)
        def _demo(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(self.n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        dummy_in = np.random.uniform(0, math.pi, self.n_qubits)
        return qml.draw(_demo)(dummy_in, weights_np)
