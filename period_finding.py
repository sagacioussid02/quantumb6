"""
period_finding.py — Shor's Period-Finding Subroutine
======================================================

Assembles the full quantum circuit and handles classical post-processing.

Circuit pipeline:
    [H^n on counting] → [Modular Exp Oracle] → [Inverse QFT] → [Measure]

Classical post-processing:
    measured k  →  continued fractions  →  period r  →  factors p, q
"""

import math
from fractions import Fraction
from dataclasses import dataclass

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

from qft import iqft_as_gate
from oracle import build_modular_exp_circuit


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class PeriodResult:
    """Output of the period-finding subroutine."""
    period: int | None
    raw_counts: dict          # {bitstring: shot_count}
    Q: int                    # register size = 2^n_count
    n_count: int
    a: int
    N: int
    top_peaks: list[dict]     # [{k, prob, fraction, period_candidate}]


@dataclass
class FactorResult:
    """Output of the full Shor's algorithm."""
    N: int
    factors: tuple[int, int] | None
    period: int | None
    base_used: int
    period_result: PeriodResult | None
    method: str               # 'quantum', 'trivial_gcd', 'trivial_even', 'failed'


# ── Circuit builder ───────────────────────────────────────────────────────────

def build_shor_circuit(n_count: int, a: int, N: int) -> QuantumCircuit:
    """
    Build the complete Shor's period-finding quantum circuit.

    Structure:
        ┌─────────────────────────────────────────────────────────────┐
        │ counting (n_count qubits)                                   │
        │ |0>^n ──[H^n]──[ctrl-U^1]──[ctrl-U^2]──...──[IQFT]──[M]  │
        │                    │           │                            │
        │ target (4 qubits)                                           │
        │ |0001> ────────────▼───────────▼──────────────────────────  │
        └─────────────────────────────────────────────────────────────┘

    Parameters:
        n_count : counting register size (8 gives Q=256 frequency bins)
        a       : base for f(x) = a^x mod N
        N       : number to factor
    """
    n_target = 4

    q_count = QuantumRegister(n_count, name="count")
    q_target = QuantumRegister(n_target, name="target")
    c_out = ClassicalRegister(n_count, name="out")

    qc = QuantumCircuit(q_count, q_target, c_out)

    # Step 1: Hadamard on counting register → uniform superposition
    # RESOLUTION: n_count qubits → Q = 2^n_count frequency bins
    qc.h(q_count)
    qc.barrier()

    # Step 2: Modular exponentiation oracle
    # REPETITION: target cycles through {1, a, a^2, ...} with period r
    mod_exp = build_modular_exp_circuit(n_count, a, N, barriers=False)
    qc.append(mod_exp.to_gate(), list(q_count) + list(q_target))
    qc.barrier()

    # Step 3: Inverse QFT on counting register
    # ALIGNMENT → PEAKS: amplitude concentrates at k = m * Q/r
    qc.append(iqft_as_gate(n_count), q_count)
    qc.barrier()

    # Step 4: Measure counting register
    qc.measure(q_count, c_out)

    return qc


# ── Classical post-processing ─────────────────────────────────────────────────

def _continued_fraction_candidates(k: int, Q: int, N: int) -> list[int]:
    """
    Given a QFT peak at position k in a Q-bin register, return period candidates.

    The peak appears near k = m * Q/r → k/Q ≈ m/r.
    Fraction.limit_denominator(N) finds the best rational with denominator ≤ N.
    """
    if k == 0:
        return []
    candidates = []
    for k_try in [k - 1, k, k + 1]:
        if k_try <= 0 or k_try >= Q:
            continue
        r = Fraction(k_try, Q).limit_denominator(N).denominator
        if r >= 2 and r not in candidates:
            candidates.append(r)
    return candidates


def extract_period_from_counts(counts: dict, Q: int, N: int, a: int) -> PeriodResult:
    """
    Parse quantum measurement results and extract the period r.

    For each measured bitstring k:
      1. Compute k/Q ≈ m/r
      2. Use continued fractions to find r candidate
      3. Verify: pow(a, r, N) == 1
      4. Also check 2r, 4r (in case we measured a sub-harmonic)
    """
    n_count = len(list(counts.keys())[0])
    total_shots = sum(counts.values())
    top_peaks = []

    # Build peak table
    for bitstring, shot_count in sorted(counts.items(), key=lambda x: -x[1])[:12]:
        k = int(bitstring, 2)
        prob = shot_count / total_shots
        frac = Fraction(k, Q).limit_denominator(N) if k > 0 else Fraction(0)
        top_peaks.append({
            "k": k,
            "bitstring": bitstring,
            "shots": shot_count,
            "prob": round(prob, 4),
            "fraction": str(frac),
            "period_candidate": frac.denominator if k > 0 else None,
        })

    # Find the period
    period_votes: dict[int, int] = {}
    for bitstring, shot_count in counts.items():
        k = int(bitstring, 2)
        for r_candidate in _continued_fraction_candidates(k, Q, N):
            for r_try in [r_candidate, r_candidate * 2, r_candidate * 4]:
                if r_try > N:
                    continue
                if pow(a, r_try, N) == 1:
                    period_votes[r_try] = period_votes.get(r_try, 0) + shot_count
                    break

    best_period = max(period_votes, key=period_votes.get) if period_votes else None

    return PeriodResult(
        period=best_period,
        raw_counts=counts,
        Q=Q,
        n_count=n_count,
        a=a,
        N=N,
        top_peaks=top_peaks,
    )


def extract_factors(a: int, r: int, N: int) -> tuple[int, int] | None:
    """
    Given the period r of f(x) = a^x mod N, compute non-trivial factors.

    Math:
        a^r ≡ 1 (mod N)
        → (a^{r/2} - 1)(a^{r/2} + 1) ≡ 0 (mod N)
        → gcd(a^{r/2} ± 1, N) gives the factors

    Returns (p, q) with p*q = N, or None if extraction fails.
    """
    if r is None or r % 2 != 0:
        return None

    x = pow(a, r // 2, N)
    if x == N - 1:   # a^{r/2} ≡ -1 mod N — trivial square root
        return None

    for candidate in [math.gcd(x - 1, N), math.gcd(x + 1, N)]:
        if 1 < candidate < N:
            other = N // candidate
            if candidate * other == N:
                return (candidate, other)

    return None


def run_shor(
    N: int,
    a: int,
    n_count: int,
    counts: dict,
) -> FactorResult:
    """
    Classical orchestration: build circuit result + extract factors.
    Called after the circuit has been run on simulator or hardware.

    Parameters:
        N       : number being factored
        a       : base used
        n_count : counting register size
        counts  : raw measurement counts from the quantum run
    """
    Q = 2 ** n_count

    period_result = extract_period_from_counts(counts, Q, N, a)
    r = period_result.period

    factors = extract_factors(a, r, N) if r else None

    return FactorResult(
        N=N,
        factors=factors,
        period=r,
        base_used=a,
        period_result=period_result,
        method="quantum",
    )
