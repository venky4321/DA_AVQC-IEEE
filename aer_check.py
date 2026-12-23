"""Gate-level noise check with Qiskit Aer (Sec. VI-L, Table 19, Fig. 11).

The trained 6-qubit / 3-layer NSL-KDD seed-0 circuit is rebuilt in Qiskit (RY embedding,
Rot = RZ RY RZ, CNOT ring with layer-dependent range) and simulated with a density-matrix
backend under three noise configurations:
  A: 2-qubit depolarising (Pauli-error probability p)
  B: A + 1-qubit depolarising at p/10
  C: B + read-out flips with probability 0.5 p
Attenuation = least-squares slope of noisy vs noiseless <Z0> over 20 NSL-KDD inputs;
effective exponent n_eff solves (1-2r)(1-4p/3)^n_eff = attenuation.
"""
from __future__ import annotations

import numpy as np


def build(x, W, n, L):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(float(x[q]), q)
    for l in range(L):
        for q in range(n):
            phi, th, om = W[l][q]
            qc.rz(float(phi), q); qc.ry(float(th), q); qc.rz(float(om), q)
        r = (l % (n - 1)) + 1
        for c in range(n):
            qc.cx(c, (c + r) % n)
    return qc


def _z0_from_counts(counts, n, shots):
    # Qiskit bit strings are little-endian: qubit 0 is the right-most character
    return sum((1 if k[-1] == "0" else -1) * v for k, v in counts.items()) / shots


def run(n_inputs=20, ps=(0.005, 0.01, 0.03, 0.05, 0.12), shots=4096):
    import torch
    torch.set_num_threads(1)
    from qiskit import transpile
    from qiskit.quantum_info import SparsePauliOp, DensityMatrix, Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    from da_avqc.data import make_split
    from da_avqc import learners as Lr

    sp = make_split("NSL-KDD", 0)
    m = Lr.train_vqc(sp, 0)
    W = m.W.detach().numpy()
    n, L = m.n, m.L
    X = sp.val_X[:n_inputs]
    Zop = SparsePauliOp("I" * (n - 1) + "Z")  # Z on qubit 0
    circs = [build(x, W, n, L) for x in X]
    basis = ["rz", "ry", "cx"]
    tc = [transpile(c, basis_gates=basis, optimization_level=0) for c in circs]
    ideal = np.array([Statevector(c).expectation_value(Zop).real for c in circs])
    ours = m.z(X)
    agree = float(np.max(np.abs(ideal - ours)))
    n2q = tc[0].count_ops().get("cx", 0); n1q = sum(v for k, v in tc[0].count_ops().items() if k != "cx")
    rows = []
    for cfg in ["A", "B", "C"]:
        for p in ps:
            nm = NoiseModel()
            # Qiskit's native depolarising parameter: depolarizing_error(p, 2) on CNOTs, p/10 on 1q gates
            nm.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx"])
            if cfg in ("B", "C"):
                nm.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["rz", "ry"])
            r = 0.5 * p if cfg == "C" else 0.0
            if cfg == "C":
                nm.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
            dm_sim = AerSimulator(method="density_matrix", noise_model=nm)
            zdm, zsh = [], []
            for c in tc:
                c1 = c.copy(); c1.save_density_matrix()
                rho = DensityMatrix(dm_sim.run(c1).result().data(0)["density_matrix"])
                zdm.append((1 - 2 * r) * rho.expectation_value(Zop).real)
                c2 = c.copy(); c2.measure_all()
                counts = dm_sim.run(c2, shots=shots, seed_simulator=1).result().get_counts()
                zsh.append(_z0_from_counts(counts, n, shots))
            zdm, zsh = np.array(zdm), np.array(zsh)
            slope = float(np.dot(ideal, zdm) / np.dot(ideal, ideal))
            slope_sh = float(np.dot(ideal, zsh) / np.dot(ideal, ideal))
            analytic = (1 - 2 * r) * (1 - 4 * p / 3) ** 6
            neff = float(np.log(slope / (1 - 2 * r)) / np.log(1 - 4 * p / 3))
            rows.append({"config": cfg, "p": p, "aer_dm": slope, "aer_shots": slope_sh, "analytic": analytic,
                         "mismatch_pct": 100 * (slope - analytic) / analytic, "neff": neff,
                         "noiseless_agreement": agree, "n_cx": n2q, "n_1q": n1q})
    return rows


if __name__ == "__main__":
    for r in run():
        print(r)
