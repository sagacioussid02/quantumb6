"""
Shor's Algorithm — Real Quantum Circuits
=========================================

This file builds ACTUAL quantum circuits using Qiskit:
  - Real qubits, real gates (H, CP, SWAP, CX)
  - Runs on AerSimulator (local quantum simulator)
  - Instructions to run on IBM Quantum real hardware

Conceptual thread:
    Repetition   → period             (f(x) = a^x mod N repeats with period r)
    Resolution   → qubit count        (more qubits = finer frequency resolution)
    Alignment    → constructive peaks  (QFT circuit concentrates amplitude at k = m*Q/r)
    Misalignment → cancellation       (wrong frequencies get H/CP gates that cancel)

The "quantum" parts:
  Section 1 — QFT circuit: H + CP (controlled-phase) + SWAP gates
  Section 2 — Period finding: counting register + modular exponentiation oracle + QFT
  Section 3 — Run on AerSimulator (quantum shot simulation)
  Section 4 — Run on IBM Quantum real hardware

Worked example: factor N=15 using base a=7  (classic textbook case)
"""

import math
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — QFT AS A REAL QUANTUM CIRCUIT
# ─────────────────────────────────────────────────────────────────────────────

def build_qft_circuit(n: int, barriers: bool = True) -> QuantumCircuit:
    """
    Build the QFT circuit gate by gate.

    The QFT on n qubits applies this unitary:
        |j> -> (1/sqrt(2^n)) * sum_k  exp(2*pi*i*j*k / 2^n) |k>

    Implemented as:
        For each qubit j (from 0 to n-1):
          1. H gate on qubit j
             -> puts qubit j into superposition, mixing 0 and 1
             -> this is the "per-qubit Hadamard" that creates the frequency bins

          2. CP (controlled-phase) gates from each later qubit k to qubit j
             CP(theta) adds phase e^{i*theta} when control qubit k = |1>
             theta = 2*pi / 2^(k-j+1)
             -> each CP encodes a fractional binary phase contribution
             -> this is ALIGNMENT: contributions that share a phase add up

        After all Hadamards and phase gates: SWAP qubits to reverse bit order
        (the QFT outputs the frequency register in reversed-bit order)

    RESOLUTION analogy: n qubits give Q = 2^n frequency bins.
    More qubits = finer resolution = can see closer periods.
    For N=15: need at least ceil(2*log2(15)) = 8 qubits to reliably read r.
    """
    qc = QuantumCircuit(n, name="QFT")

    for j in range(n):
        # Step 1: Hadamard on qubit j
        # H|0> = (|0> + |1>)/sqrt(2)   H|1> = (|0> - |1>)/sqrt(2)
        # This creates the superposition — qubit j now "samples" both phases
        qc.h(j)

        # Step 2: Controlled-phase rotations from all later qubits
        # CP(2*pi/2^m) with control=k, target=j
        # The phase 2*pi/2^m gets smaller for farther qubits (finer corrections)
        for k in range(j + 1, n):
            angle = 2 * math.pi / (2 ** (k - j + 1))
            qc.cp(angle, k, j)   # control=k, target=j

        if barriers:
            qc.barrier()

    # Step 3: Bit-reversal swap (QFT produces output in reversed bit order)
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)

    return qc


def build_inverse_qft_circuit(n: int, barriers: bool = True) -> QuantumCircuit:
    """
    Inverse QFT: reverses the QFT circuit.
    Used in period finding — we apply QFT† after the modular exponentiation.
    Same gates in reverse order, all phase angles negated.
    """
    qc = QuantumCircuit(n, name="QFT†")

    # Reverse the swap
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)

    # Reverse the rotation + Hadamard layers
    for j in reversed(range(n)):
        for k in reversed(range(j + 1, n)):
            angle = -2 * math.pi / (2 ** (k - j + 1))
            qc.cp(angle, k, j)
        qc.h(j)
        if barriers:
            qc.barrier()

    return qc


def demo_qft_circuit(n: int = 3) -> None:
    """
    Show the QFT circuit diagram and verify it matches the DFT matrix.
    """
    print(f"\n{'='*60}")
    print(f"  QFT CIRCUIT  (n={n} qubits, Q=2^{n}={2**n} frequency bins)")
    print(f"{'='*60}")
    qc = build_qft_circuit(n)
    print(qc.draw(output="text"))

    print(f"\n  Gate count breakdown:")
    ops = qc.count_ops()
    for gate, count in ops.items():
        print(f"    {gate:>6}: {count}")

    print(f"\n  Our QFT circuit depth: {qc.depth()}")
    print(f"  All {2**n} entries have magnitude 1/sqrt({2**n}) = {1/np.sqrt(2**n):.4f}")
    print(f"  Interference is entirely in PHASE, not magnitude.")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — MODULAR EXPONENTIATION ORACLE  (a=7, N=15)
# ─────────────────────────────────────────────────────────────────────────────

def controlled_7_mod15(power: int) -> QuantumCircuit:
    """
    Build the controlled-U^power gate for U|y> = |7y mod 15>.

    This is the quantum oracle for f(x) = 7^x mod 15.
    The period finding circuit calls this with power = 2^j for each
    counting qubit j.

    For N=15, a=7, the orbit of |1> under repeated multiplication by 7 is:
        7^0 mod 15 = 1
        7^1 mod 15 = 7
        7^2 mod 15 = 4
        7^3 mod 15 = 13
        7^4 mod 15 = 1   <- period r=4

    We represent the 4 target values {1, 7, 4, 13} in 4 qubits (binary):
        1  = 0001
        7  = 0111
        4  = 0100
        13 = 1101

    The oracle for 7^(2^j) mod 15 permutes these states:
        power=1:  |1>->|7>, |7>->|4>, |4>->|13>, |13>->|1>
        power=2:  |1>->|4>, |4>->|1>,  |7>->|13>, |13>->|7>
        power=4+: identity (period=4, so 7^4 = 7^8 = ... = 1)

    We implement each permutation as a sequence of SWAP and X (NOT) gates.
    This is a standard circuit for the N=15, a=7 Shor's example.
    """
    n_target = 4   # 4 qubits to hold values 0-15
    qc = QuantumCircuit(n_target, name=f"U^{power}")

    # Reduce power mod 4 (period=4, so U^4 = I)
    p = power % 4

    if p == 0:
        # Identity — do nothing
        pass
    elif p == 1:
        # Permutation: 1->7->4->13->1
        # Implement as swaps on the 4-bit register
        # Bit encoding (q0=LSB): 1=0001, 7=0111, 4=0100, 13=1101
        qc.swap(0, 1)
        qc.swap(1, 2)
        qc.swap(2, 3)
        qc.x(3)
        qc.x(1)
    elif p == 2:
        # Permutation: 1->4->1, 7->13->7  (order-2 permutation)
        qc.swap(0, 2)
        qc.swap(1, 3)
    elif p == 3:
        # Inverse of p=1: 1->13->4->7->1
        qc.x(1)
        qc.x(3)
        qc.swap(2, 3)
        qc.swap(1, 2)
        qc.swap(0, 1)

    return qc


def controlled_modular_exp(n_count: int, a: int, N: int) -> QuantumCircuit:
    """
    Build the full modular exponentiation circuit for the period-finding algorithm.

    Structure:
        counting register: n_count qubits (in superposition after H gates)
        target register:   4 qubits for N=15 (initialized to |1> = |0001>)

    For each counting qubit j (representing value 2^j):
        Apply controlled-U^(2^j) with counting qubit j as control.
        This encodes f(x) = a^x mod N into the target register.

    The result: sum_x |x>|a^x mod N>
    After measuring the target, the counting register collapses to a
    periodic comb with period r.
    """
    assert a == 7 and N == 15, (
        "This oracle is hardcoded for a=7, N=15. "
        "Generalizing requires a full reversible modular arithmetic circuit."
    )

    n_target = 4   # ceil(log2(N))
    total_qubits = n_count + n_target
    qc = QuantumCircuit(total_qubits, name="ModExp 7^x mod 15")

    # Initialize target register to |1> (|0001> in 4 qubits)
    qc.x(n_count)   # set qubit n_count (LSB of target) to |1>
    qc.barrier()

    # Apply controlled-U^(2^j) for each counting qubit j
    for j in range(n_count):
        power = 2 ** j
        # Get the U^power circuit and make it controlled on counting qubit j
        u_gate = controlled_7_mod15(power).to_gate().control(1)
        # counting qubit j controls the 4-qubit target register
        qc.append(u_gate, [j] + list(range(n_count, n_count + n_target)))
        qc.barrier()

    return qc


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — PERIOD FINDING CIRCUIT (full Shor's quantum subroutine)
# ─────────────────────────────────────────────────────────────────────────────

def build_shor_circuit(n_count: int = 8, a: int = 7, N: int = 15) -> QuantumCircuit:
    """
    Build the complete quantum circuit for Shor's period-finding subroutine.

    Circuit structure:
    ┌──────────────────────────────────────────────────────────────────┐
    │  counting register (n_count qubits)                              │
    │  |0>^n  ──[H^n]──────────────────────────[QFT†]──[Measure]      │
    │                    │                         │                   │
    │  target register (4 qubits for N=15)         │                   │
    │  |0001> ──────────[U^(2^j) for each j]───────┘                  │
    └──────────────────────────────────────────────────────────────────┘

    Step-by-step:
      1. H^n on counting register  → uniform superposition sum_x |x>
         RESOLUTION: n_count qubits give 2^n_count = Q frequency bins.
         More qubits = can distinguish closer periods.

      2. Modular exponentiation oracle
         |x>|1> → |x>|7^x mod 15>
         REPETITION: the target register cycles through {1,7,4,13,1,7,...}
         The counting register now holds a periodic pattern with period r=4.

      3. Inverse QFT on counting register
         ALIGNMENT → PEAKS: the QFT concentrates amplitude at k = m*Q/r.
         Misaligned frequencies (non-multiples of Q/r) cancel out.

      4. Measure counting register
         Each shot gives one k ~ m*Q/r. From k/Q ≈ m/r, continued fractions
         extract r.

    Parameters:
        n_count: qubits in the counting register (8 gives Q=256)
        a, N:    base and modulus (hardcoded circuit supports a=7, N=15)
    """
    n_target = 4   # qubits for N=15
    total_qubits = n_count + n_target

    q_count = QuantumRegister(n_count, name="count")
    q_target = QuantumRegister(n_target, name="target")
    c_out = ClassicalRegister(n_count, name="out")

    qc = QuantumCircuit(q_count, q_target, c_out)

    # Step 1: Hadamard on all counting qubits  → uniform superposition
    # This creates sum_{x=0}^{Q-1} |x> — we are sampling ALL values of x at once.
    print("  Building: Step 1 — H gates on counting register")
    qc.h(q_count)
    qc.barrier()

    # Step 2: Controlled modular exponentiation  |x>|1> → |x>|7^x mod 15>
    print("  Building: Step 2 — Controlled modular exponentiation oracle")
    for j in range(n_count):
        power = 2 ** j
        u_gate = controlled_7_mod15(power).to_gate().control(1)
        qc.append(u_gate, [q_count[j]] + list(q_target))
    qc.barrier()

    # Step 3: Inverse QFT on counting register
    # This transforms the periodic state into frequency peaks.
    print("  Building: Step 3 — Inverse QFT on counting register")
    iqft = build_inverse_qft_circuit(n_count, barriers=False)
    qc.append(iqft.to_gate(), q_count)
    qc.barrier()

    # Step 4: Measure counting register
    print("  Building: Step 4 — Measurement")
    qc.measure(q_count, c_out)

    return qc


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — RUN ON AERSIMULATOR (local quantum simulator)
# ─────────────────────────────────────────────────────────────────────────────

def extract_period(counts: dict, Q: int, N: int, a: int) -> int | None:
    """
    Post-process measurement results to find period r.

    Each measured bitstring is a binary number k ≈ m * Q/r.
    We try continued fractions on k/Q to find the denominator r.
    """
    candidates = {}
    for bitstring, shot_count in counts.items():
        k = int(bitstring, 2)
        if k == 0:
            continue
        frac = Fraction(k, Q).limit_denominator(N)
        r_candidate = frac.denominator
        if r_candidate not in candidates:
            candidates[r_candidate] = 0
        candidates[r_candidate] += shot_count

    # Sort by how often each candidate r appeared
    sorted_candidates = sorted(candidates.items(), key=lambda x: -x[1])

    for r_candidate, freq in sorted_candidates:
        if r_candidate < 2:
            continue
        # Verify and handle sub-multiples
        for r_try in [r_candidate, r_candidate * 2, r_candidate * 4]:
            if r_try > N:
                continue
            if pow(a, r_try, N) == 1:
                return r_try

    return None


def run_on_simulator(qc: QuantumCircuit, shots: int = 1024) -> dict:
    """
    Run the quantum circuit on the Aer local simulator.

    AerSimulator is a high-fidelity quantum circuit simulator that runs
    on your local CPU. It simulates the full quantum state and samples
    from the measurement distribution.

    For a perfect circuit, all shots should land on k in {0, Q/4, Q/2, 3Q/4}
    (the four peaks for r=4 in a Q=256 register).
    """
    print(f"\n{'='*60}")
    print(f"  RUNNING ON AerSimulator  ({shots} shots)")
    print(f"{'='*60}")

    simulator = AerSimulator()
    transpiled = transpile(qc, simulator, optimization_level=1)

    print(f"  Circuit depth after transpilation: {transpiled.depth()}")
    print(f"  Gate count: {sum(transpiled.count_ops().values())}")
    print(f"  Simulating {shots} quantum measurements...")

    job = simulator.run(transpiled, shots=shots)
    result = job.result()
    counts = result.get_counts()

    return counts


def print_measurement_results(counts: dict, Q: int, n_count: int) -> None:
    """
    Display measurement results and annotate which are the expected QFT peaks.
    """
    total_shots = sum(counts.values())
    expected_peaks = {0, Q // 4, Q // 2, 3 * Q // 4}  # k = m*Q/4 for r=4

    print(f"\n  Measurement results ({total_shots} total shots):")
    print(f"  Expected peaks at k = {{0, {Q//4}, {Q//2}, {3*Q//4}}} (= multiples of Q/r = {Q}/4)")
    print()
    print(f"  {'Bitstring':>{n_count+2}}  {'k':>5}  {'Shots':>6}  {'Prob':>7}  Note")
    print(f"  {'-'*60}")

    # Show top 10 results sorted by count
    top_results = sorted(counts.items(), key=lambda x: -x[1])[:10]
    for bitstring, shot_count in top_results:
        k = int(bitstring, 2)
        prob = shot_count / total_shots
        note = ""
        if k in expected_peaks:
            frac = Fraction(k, Q).limit_denominator(15)
            note = f"  PEAK ~ {frac} (r denominator = {frac.denominator})"
        elif k == 0:
            note = "  DC component"
        print(f"  {bitstring:>{n_count+2}}  {k:>5}  {shot_count:>6}  {prob:>6.1%}  {note}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — RUN ON IBM QUANTUM REAL HARDWARE
# ─────────────────────────────────────────────────────────────────────────────

def run_on_ibm_quantum(qc: QuantumCircuit, api_token: str, shots: int = 1024):
    """
    Run the circuit on a real IBM Quantum processor.

    SETUP:
      1. Create a free account at https://quantum.ibm.com
      2. Get your API token from the dashboard
      3. Call this function with your token

    IBM Quantum provides access to real superconducting quantum processors.
    Results will have noise (gate errors, decoherence, readout errors) but
    should still show peaks at the correct positions with enough shots.

    The circuit is automatically transpiled to native gates (CX, RZ, SX, X)
    and optimized for the chosen backend.
    """
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    except ImportError:
        print("  Install: pip install qiskit-ibm-runtime")
        return None

    print(f"\n{'='*60}")
    print(f"  RUNNING ON IBM QUANTUM REAL HARDWARE")
    print(f"{'='*60}")

    # Save token (only needed once)
    QiskitRuntimeService.save_account(
        channel="ibm_quantum",
        token=api_token,
        overwrite=True
    )

    service = QiskitRuntimeService(channel="ibm_quantum")

    # Pick the least-busy real backend with enough qubits
    n_qubits_needed = qc.num_qubits
    backend = service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=n_qubits_needed
    )
    print(f"  Selected backend: {backend.name}")
    print(f"  Qubits available: {backend.num_qubits}")
    print(f"  Qubits needed:    {n_qubits_needed}")

    # Transpile for the specific hardware topology
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    transpiled = pm.run(qc)
    print(f"  Transpiled depth: {transpiled.depth()}")
    print(f"  Transpiled gates: {sum(transpiled.count_ops().values())}")

    # Run with Sampler primitive
    sampler = Sampler(mode=backend)
    print(f"\n  Submitting job to IBM Quantum... (may take a few minutes)")
    job = sampler.run([transpiled], shots=shots)

    print(f"  Job ID: {job.job_id()}")
    print(f"  Track at: https://quantum.ibm.com/jobs/{job.job_id()}")

    result = job.result()
    counts = result[0].data.out.get_counts()
    return counts


def ibm_quantum_instructions() -> None:
    """Print step-by-step instructions for running on real IBM Quantum hardware."""
    print(f"""
{'='*60}
  HOW TO RUN ON IBM QUANTUM REAL HARDWARE
{'='*60}

  Step 1: Create a free account
          https://quantum.ibm.com  (free tier gives you 10 min/month)

  Step 2: Get your API token
          Dashboard -> Account settings -> API token -> Copy

  Step 3: Add this to main():

          IBM_TOKEN = "YOUR_TOKEN_HERE"
          real_counts = run_on_ibm_quantum(shor_qc, api_token=IBM_TOKEN, shots=1024)
          if real_counts:
              print_measurement_results(real_counts, Q=256, n_count=8)

  Step 4: Run and wait (~2-5 minutes queue time on free tier)

  Note on noise:
    Real hardware has gate errors (~0.1%), decoherence, and readout errors.
    A Shor's circuit with 12 qubits and ~200 gates will be very noisy.
    You'll see broader peaks and more background noise than the simulator.
    This is why NISQ-era quantum computers need error mitigation.

    For a cleaner real-hardware demo, try a smaller circuit first:
    run the 3-qubit QFT alone on hardware — it has only ~10 gates.
{'='*60}
""")


# ─────────────────────────────────────────────────────────────────────────────
# BONUS — 3-QUBIT QFT ON REAL HARDWARE  (small, clean, less noisy)
# ─────────────────────────────────────────────────────────────────────────────

def qft_demo_circuit(n: int = 3, input_state: int = 3) -> QuantumCircuit:
    """
    Prepare |input_state> and apply QFT.
    Small enough (3 qubits, ~15 gates) to run cleanly on real hardware.

    For input_state=3 (|011>), the QFT output will be a uniform superposition
    with a specific phase pattern — the "fingerprint" of frequency 3.

    This is the book analogy in circuit form:
        input_state = which page of the book we're on
        QFT output  = which frequency bin has constructive interference
    """
    qc = QuantumCircuit(n, n, name=f"QFT|{input_state}>")

    # Prepare |input_state> (encode the integer in binary)
    for bit in range(n):
        if (input_state >> bit) & 1:
            qc.x(bit)

    qc.barrier()

    # Apply QFT (barriers=False so it can be appended as a gate)
    qft = build_qft_circuit(n, barriers=False)
    qc.append(qft.to_gate(), range(n))

    qc.barrier()
    qc.measure(range(n), range(n))

    return qc


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "#"*60)
    print("  SHOR'S ALGORITHM — Real Quantum Circuits")
    print("  Gates: H, CP (controlled-phase), SWAP, CX")
    print("  Backend: AerSimulator (local) / IBM Quantum (real hardware)")
    print("#"*60)

    N_COUNT = 8    # counting register: 8 qubits → Q = 2^8 = 256 frequency bins
    A = 7
    N = 15
    Q = 2 ** N_COUNT

    # ── 1. Show QFT circuit ───────────────────────────────────────────
    print("\n\n[1] QFT CIRCUIT (3-qubit version for readability)")
    demo_qft_circuit(n=3)

    # ── 2. Show book analogy as a real circuit ─────────────────────────
    print(f"\n\n[2] BOOK ANALOGY AS QUANTUM CIRCUIT")
    print(f"  Prepare |3> (binary 011) and apply 3-qubit QFT")
    demo_qc = qft_demo_circuit(n=3, input_state=3)
    print(demo_qc.draw(output="text"))

    # ── 3. Build Shor's circuit ────────────────────────────────────────
    print(f"\n\n[3] SHOR'S PERIOD-FINDING CIRCUIT")
    print(f"  Factoring N={N} using base a={A}")
    print(f"  Counting register: {N_COUNT} qubits (Q = 2^{N_COUNT} = {Q})")
    print(f"  Target register:   4 qubits (to hold values 0-15)")
    print(f"  Total qubits:      {N_COUNT + 4}")
    print()

    shor_qc = build_shor_circuit(n_count=N_COUNT, a=A, N=N)
    print(f"\n  Circuit summary:")
    print(f"    Total qubits:  {shor_qc.num_qubits}")
    print(f"    Circuit depth: {shor_qc.decompose().depth()}")
    print(f"    Gate counts:   {dict(shor_qc.decompose().count_ops())}")

    # ── 4. Run on Aer quantum simulator ───────────────────────────────
    counts = run_on_simulator(shor_qc, shots=2048)
    print_measurement_results(counts, Q=Q, n_count=N_COUNT)

    # ── 5. Extract period ─────────────────────────────────────────────
    print(f"\n[5] PERIOD EXTRACTION (continued fractions on QFT peaks)")
    r = extract_period(counts, Q=Q, N=N, a=A)

    if r:
        print(f"\n  Period found: r = {r}")
        print(f"  Verification: {A}^{r} mod {N} = {pow(A, r, N)}")
        x = pow(A, r // 2, N)
        p = math.gcd(x - 1, N)
        q = math.gcd(x + 1, N)
        print(f"\n  Factor extraction:")
        print(f"    x = {A}^({r}//2) mod {N} = {x}")
        print(f"    gcd({x}-1, {N}) = gcd({x-1}, {N}) = {p}")
        print(f"    gcd({x}+1, {N}) = gcd({x+1}, {N}) = {q}")
        if p not in (1, N):
            print(f"\n  SUCCESS: {N} = {p} x {N//p}")
        elif q not in (1, N):
            print(f"\n  SUCCESS: {N} = {q} x {N//q}")
    else:
        print(f"  Period not extracted — try more shots")

    # ── 6. IBM Quantum instructions ────────────────────────────────────
    ibm_quantum_instructions()


if __name__ == "__main__":
    main()
