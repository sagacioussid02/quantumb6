"""
oracle.py — Modular Exponentiation Oracle
==========================================

Quantum circuit for the oracle U|y> = |a*y mod N>.

Currently hardcoded for a=7, N=15 — the classic textbook case.
The orbit of |1> under repeated multiplication by 7 mod 15 is:
    7^0 = 1,  7^1 = 7,  7^2 = 4,  7^3 = 13,  7^4 = 1  (period r=4)

The oracle encodes this as a sequence of SWAP + X gates that
permute the 4-qubit target register {0001, 0111, 0100, 1101}.

For each counting qubit j, we apply controlled-U^(2^j):
    j=0  power=1:  1->7->4->13->1
    j=1  power=2:  1->4->1, 7->13->7   (order-2 swap)
    j=2+ power=4+: identity (7^4 = 1 mod 15)

Generalizing to arbitrary (a, N) requires a full reversible
modular arithmetic circuit — a significant engineering effort.
This file is the right place to add that when needed.
"""

from qiskit import QuantumCircuit


SUPPORTED = {(7, 15)}


def controlled_modular_mult(a: int, N: int, power: int) -> QuantumCircuit:
    """
    Build the circuit for controlled-U^power where U|y> = |a*y mod N>.

    Parameters:
        a     : base (currently only a=7 supported)
        N     : modulus (currently only N=15 supported)
        power : exponent (will be 2^j for counting qubit j)

    Returns:
        QuantumCircuit on 4 qubits (the target register for N=15)
    """
    if (a, N) not in SUPPORTED:
        raise NotImplementedError(
            f"Oracle for a={a}, N={N} is not implemented. "
            f"Supported: {SUPPORTED}. "
            f"Generalizing requires a full reversible modular arithmetic circuit."
        )

    return _oracle_7_mod15(power)


def _oracle_7_mod15(power: int) -> QuantumCircuit:
    """
    Oracle for U|y> = |7y mod 15>, applied power times.

    Target register layout (q0=LSB):
        |1>  = 0001
        |7>  = 0111
        |4>  = 0100
        |13> = 1101

    Permutations:
        power % 4 == 0: identity
        power % 4 == 1: cycle  1 -> 7 -> 4 -> 13 -> 1
        power % 4 == 2: swaps  1 <-> 4,  7 <-> 13
        power % 4 == 3: cycle  1 -> 13 -> 4 -> 7 -> 1  (inverse of p=1)
    """
    n_target = 4
    qc = QuantumCircuit(n_target, name=f"U^{power}")
    p = power % 4

    if p == 0:
        pass   # identity

    elif p == 1:
        # 1(0001) -> 7(0111) -> 4(0100) -> 13(1101) -> 1(0001)
        qc.swap(0, 1)
        qc.swap(1, 2)
        qc.swap(2, 3)
        qc.x(3)
        qc.x(1)

    elif p == 2:
        # 1(0001) <-> 4(0100),   7(0111) <-> 13(1101)
        qc.swap(0, 2)
        qc.swap(1, 3)

    elif p == 3:
        # inverse of p=1
        qc.x(1)
        qc.x(3)
        qc.swap(2, 3)
        qc.swap(1, 2)
        qc.swap(0, 1)

    return qc


def build_modular_exp_circuit(n_count: int, a: int, N: int, barriers: bool = True) -> QuantumCircuit:
    """
    Build the full modular exponentiation circuit used in Shor's algorithm.

    For each counting qubit j (0 to n_count-1):
        Apply controlled-U^(2^j) with counting qubit j as control.

    The target register starts as |1> (|0001> for N=15).
    After this circuit:
        sum_{x=0}^{Q-1} |x> -> sum_x |x>|a^x mod N>

    This is the quantum oracle that encodes the periodic function
    f(x) = a^x mod N into the joint state of both registers.

    Parameters:
        n_count : qubits in the counting register
        a       : base for modular exponentiation
        N       : modulus (number to factor)
    """
    n_target = 4   # ceil(log2(N)) for N=15
    total = n_count + n_target

    qc = QuantumCircuit(total, name=f"ModExp {a}^x mod {N}")

    # Initialize target to |1> = |0001>
    qc.x(n_count)   # set LSB of target register to 1
    if barriers:
        qc.barrier()

    for j in range(n_count):
        power = 2 ** j
        u_gate = controlled_modular_mult(a, N, power).to_gate().control(1)
        qc.append(u_gate, [j] + list(range(n_count, n_count + n_target)))
        if barriers:
            qc.barrier()

    return qc
