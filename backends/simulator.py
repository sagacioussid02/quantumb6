"""
backends/simulator.py — AerSimulator Backend
=============================================

Runs Qiskit circuits on the local AerSimulator (classical quantum simulation).
No internet, no account needed. Ideal for development and testing.
"""

from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


@dataclass
class SimulatorResult:
    counts: dict
    shots: int
    circuit_depth: int
    gate_count: int
    backend_name: str = "AerSimulator"


def run(qc: QuantumCircuit, shots: int = 2048, optimization_level: int = 1) -> SimulatorResult:
    """
    Transpile and run a circuit on the local AerSimulator.

    Parameters:
        qc                 : the circuit to run
        shots              : number of measurement repetitions
        optimization_level : Qiskit transpiler optimization (0–3)

    Returns:
        SimulatorResult with counts and circuit metadata
    """
    backend = AerSimulator()
    transpiled = transpile(qc, backend, optimization_level=optimization_level)

    job = backend.run(transpiled, shots=shots)
    result = job.result()
    counts = result.get_counts()

    return SimulatorResult(
        counts=counts,
        shots=shots,
        circuit_depth=transpiled.depth(),
        gate_count=sum(transpiled.count_ops().values()),
    )
