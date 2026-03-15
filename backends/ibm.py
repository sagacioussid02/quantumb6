"""
backends/ibm.py — IBM Quantum Real Hardware Backend
=====================================================

Runs circuits on real IBM Quantum superconducting processors.

Setup:
  1. Create a free account at https://quantum.ibm.com
  2. Get API token: Dashboard -> Account settings -> API token
  3. Pass the token to run() or set env var IBM_QUANTUM_TOKEN

Free tier gives ~10 minutes of quantum compute per month.
"""

import os
from dataclasses import dataclass

from qiskit import QuantumCircuit


@dataclass
class IBMResult:
    counts: dict
    shots: int
    job_id: str
    backend_name: str
    circuit_depth: int
    gate_count: int
    job_url: str


def run(
    qc: QuantumCircuit,
    api_token: str | None = None,
    shots: int = 1024,
    optimization_level: int = 1,
    backend_name: str | None = None,
) -> IBMResult:
    """
    Transpile and run a circuit on real IBM Quantum hardware.

    Automatically picks the least-busy backend with enough qubits
    unless backend_name is specified.

    Parameters:
        qc               : circuit to run
        api_token        : IBM Quantum API token (or set IBM_QUANTUM_TOKEN env var)
        shots            : measurement repetitions (max 4096 on free tier)
        optimization_level: transpiler optimization (1 recommended for NISQ)
        backend_name     : specific backend e.g. 'ibm_kyoto' (None = least busy)

    Returns:
        IBMResult with counts and job tracking info
    """
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    except ImportError:
        raise ImportError("Run: pip install qiskit-ibm-runtime")

    token = api_token or os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise ValueError(
            "IBM Quantum API token required. "
            "Pass api_token= or set the IBM_QUANTUM_TOKEN environment variable."
        )

    QiskitRuntimeService.save_account(channel="ibm_quantum", token=token, overwrite=True)
    service = QiskitRuntimeService(channel="ibm_quantum")

    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(
            operational=True,
            simulator=False,
            min_num_qubits=qc.num_qubits,
        )

    pm = generate_preset_pass_manager(backend=backend, optimization_level=optimization_level)
    transpiled = pm.run(qc)

    sampler = Sampler(mode=backend)
    job = sampler.run([transpiled], shots=shots)
    result = job.result()
    counts = result[0].data.out.get_counts()

    return IBMResult(
        counts=counts,
        shots=shots,
        job_id=job.job_id(),
        backend_name=backend.name,
        circuit_depth=transpiled.depth(),
        gate_count=sum(transpiled.count_ops().values()),
        job_url=f"https://quantum.ibm.com/jobs/{job.job_id()}",
    )
