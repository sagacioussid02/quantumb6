"""
main.py — Demo Runner
======================

Runs the full demonstration end-to-end:
  1. QFT circuit diagram (3-qubit)
  2. Book analogy: prepare |3> and apply QFT
  3. Shor's circuit on simulator
  4. Period and factor extraction

To run the API server instead:
    uvicorn api:app --reload --port 8001
    Then open http://localhost:8001/docs
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import math
from qft import build_qft_circuit, qft_demo_circuit
from oracle import SUPPORTED
from period_finding import build_shor_circuit, run_shor
from backends.simulator import run as run_simulator


def print_separator(title: str = "") -> None:
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
    else:
        print(f"\n{'─'*60}")


def main():
    print("\n" + "#"*60)
    print("  SHOR'S ALGORITHM — Quantum Circuits Demo")
    print("  Conceptual thread:")
    print("    Repetition   → period")
    print("    Resolution   → qubit count (Q = 2^n)")
    print("    Alignment    → constructive interference (QFT peaks)")
    print("    Misalignment → cancellation (zero amplitudes)")
    print("#"*60)

    # ── 1. QFT circuit ────────────────────────────────────────────
    print_separator("[1] QFT Circuit (3 qubits)")
    qft_qc = build_qft_circuit(3)
    print(qft_qc.draw(output="text"))
    print(f"\n  Gates: {dict(qft_qc.count_ops())}")
    print(f"  Depth: {qft_qc.depth()}")

    # ── 2. Book analogy ───────────────────────────────────────────
    print_separator("[2] Book Analogy — QFT|3> on simulator")
    print("  Input state: |3> = |011>  (page 3 of an 8-page book)")
    print("  Note: QFT on a single basis state |j> gives UNIFORM measurement")
    print("  probabilities — all |k> equally likely. The structure is in the")
    print("  PHASES, not magnitudes. Peaks emerge only for PERIODIC superpositions")
    print("  (which is what Shor's oracle creates in Section 3).")
    demo_qc = qft_demo_circuit(3, input_state=3)
    demo_result = run_simulator(demo_qc, shots=1024)
    print(f"\n  Measurement counts (1024 shots, expect ~128 each = uniform):")
    for bitstring, count in sorted(demo_result.counts.items()):
        k = int(bitstring, 2)
        bar = "█" * (count // 20)
        print(f"    k={k:>2} ({bitstring})  {count:>5} shots  {bar}")

    # ── 3. Shor's circuit ─────────────────────────────────────────
    N_COUNT = 8
    A, N = 7, 15
    Q = 2 ** N_COUNT

    print_separator(f"[3] Shor's Circuit — factoring N={N}, a={A}")
    print(f"  Counting register: {N_COUNT} qubits  (Q = 2^{N_COUNT} = {Q} frequency bins)")
    print(f"  Target register:   4 qubits  (holds values 0–15)")
    print(f"  Total qubits:      {N_COUNT + 4}")

    shor_qc = build_shor_circuit(n_count=N_COUNT, a=A, N=N)
    decomposed = shor_qc.decompose()
    print(f"\n  Circuit stats:")
    print(f"    Depth:      {decomposed.depth()}")
    print(f"    Gate types: {dict(decomposed.count_ops())}")

    # ── 4. Run on simulator ───────────────────────────────────────
    print_separator("[4] AerSimulator (2048 shots)")
    print(f"  Expected peaks at k = {{0, {Q//4}, {Q//2}, {3*Q//4}}}  (multiples of Q/r = {Q}/4)")
    sim_result = run_simulator(shor_qc, shots=2048)

    print(f"\n  Top measurement results:")
    print(f"  {'k':>5}  {'Shots':>6}  {'Prob':>7}  {'k/Q':>8}  {'~m/r':>8}  Note")
    print(f"  {'─'*60}")
    expected_peaks = {0, Q // 4, Q // 2, 3 * Q // 4}
    top = sorted(sim_result.counts.items(), key=lambda x: -x[1])[:8]
    for bitstring, count in top:
        k = int(bitstring, 2)
        from fractions import Fraction
        frac = Fraction(k, Q).limit_denominator(N) if k > 0 else Fraction(0)
        note = "  *** PEAK" if k in expected_peaks else ""
        print(f"  {k:>5}  {count:>6}  {count/2048:>6.1%}  {k/Q:>8.4f}  {str(frac):>8}{note}")

    # ── 5. Period + factors ───────────────────────────────────────
    print_separator("[5] Period Extraction + Factoring")
    factor_result = run_shor(N=N, a=A, n_count=N_COUNT, counts=sim_result.counts)

    if factor_result.period:
        r = factor_result.period
        print(f"  Period found: r = {r}")
        print(f"  Verification: {A}^{r} mod {N} = {pow(A, r, N)}  ✓")
        x = pow(A, r // 2, N)
        p = math.gcd(x - 1, N)
        q = math.gcd(x + 1, N)
        print(f"\n  Factor extraction:")
        print(f"    x = {A}^({r}//2) mod {N} = {x}")
        print(f"    gcd({x}-1, {N}) = gcd({x-1}, {N}) = {p}")
        print(f"    gcd({x}+1, {N}) = gcd({x+1}, {N}) = {q}")

    if factor_result.factors:
        p, q = factor_result.factors
        print(f"\n  SUCCESS: {N} = {p} × {q}")

    # ── 6. API instructions ───────────────────────────────────────
    print_separator("API Server")
    print("  To expose these circuits as REST endpoints:")
    print()
    print("    uvicorn api:app --reload --port 8001")
    print()
    print("  Then try:")
    print("    http://localhost:8001/docs             (interactive docs)")
    print("    GET  /circuit/qft/3                    (QFT circuit diagram)")
    print("    POST /run/qft   {n_qubits:3, input_state:3, shots:1024}")
    print("    POST /run/shor  {N:15, a:7, n_count:8, shots:2048}")
    print()
    print("  For IBM Quantum real hardware, import and call:")
    print("    from backends.ibm import run as run_ibm")
    print("    run_ibm(shor_qc, api_token='YOUR_TOKEN')")

    print("\n" + "#"*60 + "\n")


if __name__ == "__main__":
    main()
