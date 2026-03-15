"""
qft.py — Quantum Fourier Transform Circuit
===========================================

Builds the QFT and inverse QFT as real Qiskit quantum circuits.

Gates used:
  H  (Hadamard)           — creates superposition, opens frequency bins
  CP (controlled-phase)   — encodes fractional binary phases (alignment)
  SWAP                    — bit-reversal at the end

Conceptual mapping:
  Resolution   = n qubits → Q = 2^n frequency bins
  Alignment    = CP gates accumulate phases that constructively interfere
  Misalignment = mismatched phases cancel across the SWAP layer
"""

import math
from qiskit import QuantumCircuit


def build_qft_circuit(n: int, barriers: bool = True) -> QuantumCircuit:
    """
    Build the n-qubit QFT circuit gate by gate.

    Implements the unitary:
        F|j> = (1/sqrt(2^n)) * sum_{k=0}^{2^n - 1} exp(2*pi*i*j*k / 2^n) |k>

    Circuit structure (n=3 example):
        q0: ─H─■────────■────────────────────X─
               P(π/2)   P(π/4)               │
        q1: ───■─────────┼─────H─■───────────┼─
                         │       P(π/2)      │
        q2: ─────────────■───────■───────H───X─

    The H gate on qubit j opens the j-th frequency register.
    Each CP(2π/2^m) gate adds a fractional phase that encodes
    how far through the period we are at that binary position.

    Parameters:
        n        : number of qubits
        barriers : include barrier instructions (set False to use as sub-circuit gate)
    """
    qc = QuantumCircuit(n, name="QFT")

    for j in range(n):
        qc.h(j)

        for k in range(j + 1, n):
            angle = 2 * math.pi / (2 ** (k - j + 1))
            qc.cp(angle, k, j)

        if barriers:
            qc.barrier()

    for i in range(n // 2):
        qc.swap(i, n - 1 - i)

    return qc


def build_inverse_qft_circuit(n: int, barriers: bool = True) -> QuantumCircuit:
    """
    Build the n-qubit inverse QFT circuit (QFT†).

    Same as QFT but gates applied in reverse order with negated phase angles.
    Used in Shor's algorithm after the modular exponentiation oracle —
    the IQFT converts the periodic quantum state into measurable frequency peaks.
    """
    qc = QuantumCircuit(n, name="IQFT")

    for i in range(n // 2):
        qc.swap(i, n - 1 - i)

    for j in reversed(range(n)):
        for k in reversed(range(j + 1, n)):
            angle = -2 * math.pi / (2 ** (k - j + 1))
            qc.cp(angle, k, j)
        qc.h(j)
        if barriers:
            qc.barrier()

    return qc


def qft_as_gate(n: int):
    """Return the QFT as a Qiskit Gate (no barriers, suitable for appending into other circuits)."""
    return build_qft_circuit(n, barriers=False).to_gate(label="QFT")


def iqft_as_gate(n: int):
    """Return the inverse QFT as a Qiskit Gate."""
    return build_inverse_qft_circuit(n, barriers=False).to_gate(label="IQFT")


def qft_demo_circuit(n: int, input_state: int) -> QuantumCircuit:
    """
    Prepare |input_state> and apply the QFT. Ready to run on simulator or hardware.

    This is the 'book analogy' in circuit form:
      input_state = which page of the book we're on
      QFT output  = which frequency bin has constructive interference
    """
    qc = QuantumCircuit(n, n, name=f"QFT|{input_state}>")

    for bit in range(n):
        if (input_state >> bit) & 1:
            qc.x(bit)

    qc.barrier()
    qc.append(qft_as_gate(n), range(n))
    qc.barrier()
    qc.measure(range(n), range(n))

    return qc
