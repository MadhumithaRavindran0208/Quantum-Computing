"""
Stages 3-4: QAOA (Qiskit) + SciPy COBYLA, sampling, NISQ noise emulation, and decoding.
CIT – IBM Qiskit Fall Fest 2026

Simulation is exact statevector (no hardware, no shot noise in the optimisation loop);
the QUBO is diagonal, so <H> = sum_x |amp(x)|^2 * E(x).
Supports:
  1. Noiseless exact statevector simulation.
  2. Depolarizing noise channel emulation & approximation ratio analysis (NISQ constraints).
  3. Real IBM Quantum hardware sampling via SamplerV2 (qiskit-ibm-runtime).
  4. qBraid cloud device execution (QPU / cloud simulator).
"""
import json
import os
import time
import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
try:
    from qiskit.circuit.library import qaoa_ansatz as _build_qaoa_ansatz
except ImportError:
    from qiskit.circuit.library import QAOAAnsatz as _build_qaoa_ansatz
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from .qubo import energies, decode
from .ising import to_ising as _to_ising_core


def to_ising(q):
    """QUBO -> (SparsePauliOp cost Hamiltonian, offset) delegating to unified ising engine."""
    return _to_ising_core(q)


def _decode_samples(q, E, p, samples, noise_rate=0.0):
    """Pick lowest-energy valid bitstring from unique sample indices and compute approximation ratio."""
    valid = [s for s in samples if decode(q, int(s))[1]]
    chosen = min(valid, key=lambda s: E[s]) if valid else None

    # Compute approximation ratio alpha = (E_worst - E_chosen) / (E_worst - E_opt)
    e_min, e_max = float(E.min()), float(E.max())
    denom = e_max - e_min
    if chosen is not None and denom > 1e-9:
        approx_ratio = float((e_max - E[chosen]) / denom)
    else:
        approx_ratio = 0.0

    return dict(
        chosen=None if chosen is None else int(chosen),
        paths=None if chosen is None else decode(q, int(chosen))[0],
        valid_sample_frac=len(valid) / len(samples) if len(samples) else 0.0,
        p_ground=float(p[np.isclose(E, E.min())].sum()),
        approx_ratio=approx_ratio,
        noise_rate=float(noise_rate)
    )


def _resolve_pretrained_theta(reps=3, optimal_theta=None, optimal_gamma=None, optimal_beta=None):
    """Resolve pre-trained [beta_0.., gamma_0..] parameter vector if provided."""
    if optimal_theta is not None:
        theta = np.asarray(optimal_theta, dtype=float)
        resolved_reps = len(theta) // 2 if len(theta) >= 2 else int(reps)
        return theta, resolved_reps
    if optimal_gamma is not None and optimal_beta is not None:
        g = np.asarray(optimal_gamma, dtype=float)
        b = np.asarray(optimal_beta, dtype=float)
        return np.concatenate([b, g]), len(g)
    return None, int(reps)


def build_bound_circuit(
    q,
    reps=3,
    optimal_theta=None,
    optimal_gamma=None,
    optimal_beta=None,
    measure=True,
    backend=None,
    optimization_level=1,
):
    """
    Construct and optionally transpile a parameter-bound QAOA circuit ready for QPU execution
    without invoking any classical optimizer.
    """
    theta, resolved_reps = _resolve_pretrained_theta(
        reps=reps,
        optimal_theta=optimal_theta,
        optimal_gamma=optimal_gamma,
        optimal_beta=optimal_beta,
    )
    if theta is None:
        raise ValueError("Provide optimal_theta or (optimal_gamma, optimal_beta) to build a bound circuit.")
    op, _ = to_ising(q)
    qc = _build_qaoa_ansatz(op, reps=resolved_reps).assign_parameters(theta)
    if measure:
        qc.measure_all()
    if backend is not None:
        pm = generate_preset_pass_manager(backend=backend, optimization_level=optimization_level)
        return pm.run(qc)
    return transpile(qc, basis_gates=["rz", "rx", "h", "cx"], optimization_level=optimization_level)


def export_trained_parameters(sim_result, reps=None, filepath=None):
    """Serialize trained QAOA parameters from either a dict or QAOAResult."""
    if hasattr(sim_result, "export_parameters"):
        return sim_result.export_parameters(filepath=filepath)
    theta = sim_result.get("optimal_theta") or sim_result.get("theta")
    theta_arr = np.asarray(theta, dtype=float) if theta is not None else np.array([], dtype=float)
    resolved_reps = int(reps or sim_result.get("reps") or (len(theta_arr) // 2 if len(theta_arr) >= 2 else 1))
    betas = [float(x) for x in theta_arr[:resolved_reps]]
    gammas = [float(x) for x in theta_arr[resolved_reps:]]
    payload = {
        "reps": resolved_reps,
        "optimal_gamma": gammas,
        "optimal_beta": betas,
        "optimal_theta": betas + gammas,
        "expected_energy": float(sim_result.get("expectation", sim_result.get("expected_energy", 0.0))),
        "nfev": int(sim_result.get("nfev", 0)),
    }
    if filepath:
        with open(filepath, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return payload


def run_qaoa(
    q,
    reps=3,
    seed=0,
    maxiter=150,
    restarts=3,
    shots=2048,
    noise_rate=0.0,
    optimal_theta=None,
    optimal_gamma=None,
    optimal_beta=None,
):
    """
    Run QAOA parameter optimization (or inference-only evaluation when pre-trained parameters
    are supplied) with exact statevector expectation, linear-ramp initialization, and optional noise.
    """
    from .qaoa_backends.common import linear_ramp_schedule

    t0 = time.perf_counter()
    n, E = len(q.Q), energies(q)
    pretrained_theta, resolved_reps = _resolve_pretrained_theta(
        reps=reps,
        optimal_theta=optimal_theta,
        optimal_gamma=optimal_gamma,
        optimal_beta=optimal_beta,
    )
    op, _ = to_ising(q)
    ansatz = transpile(_build_qaoa_ansatz(op, reps=resolved_reps), basis_gates=["rz", "rx", "h", "cx"], optimization_level=0)
    rng = np.random.default_rng(seed)

    def probs(theta):
        return Statevector(ansatz.assign_parameters(theta)).probabilities()

    if pretrained_theta is not None:
        best_theta = pretrained_theta
        p_ideal = probs(best_theta)
        best_fun = float(p_ideal @ E)
        hist = [best_fun]
        nfev = 0
    else:
        hist, best, nfev = [], None, 0
        ramp_dts = [0.4, 0.7, 0.55]
        for r_idx in range(max(1, restarts)):
            trace = []
            def f(theta):
                v = float(probs(theta) @ E)
                trace.append(v)
                return v
            dt = ramp_dts[r_idx % len(ramp_dts)]
            gammas0, betas0 = linear_ramp_schedule(resolved_reps, dt=dt)
            if r_idx >= 2:
                gammas0 = gammas0 + rng.normal(0.0, 0.08, resolved_reps)
                betas0 = betas0 + rng.normal(0.0, 0.08, resolved_reps)
            init_theta = np.concatenate([betas0, gammas0])
            r = minimize(
                f,
                init_theta,
                method="COBYLA",
                options={"maxiter": maxiter, "rhobeg": 0.25}
            )
            nfev += r.nfev
            if best is None or r.fun < best.fun:
                best, hist = r, trace
        best_theta = np.asarray(best.x, dtype=float)
        best_fun = float(best.fun)
        p_ideal = probs(best_theta)

    t_opt = time.perf_counter() - t0

    # Apply depolarizing noise channel if specified (modeling physical NISQ gate infidelities)
    clamped_noise = min(max(float(noise_rate), 0.0), 1.0)
    if clamped_noise > 0.0:
        p_noisy = (1.0 - clamped_noise) * p_ideal + (clamped_noise / (2 ** n))
        p = p_noisy / p_noisy.sum()
    else:
        p = p_ideal

    # Stage 4: sample, keep lowest-energy sample that selects exactly one path per flow.
    samples = np.unique(rng.choice(2 ** n, size=shots, p=p / p.sum()))
    dec = _decode_samples(q, E, p, samples, noise_rate=clamped_noise)

    opt_betas = [float(x) for x in best_theta[:resolved_reps]]
    opt_gammas = [float(x) for x in best_theta[resolved_reps:]]

    return dict(
        probs=p,
        E=E,
        expectation=best_fun,
        theta=best_theta,
        optimal_theta=list(opt_betas + opt_gammas),
        optimal_gamma=opt_gammas,
        optimal_beta=opt_betas,
        history=hist,
        nfev=nfev,
        n_qubits=n,
        depth=ansatz.depth(),
        reps=resolved_reps,
        time_s=t_opt,
        **dec
    )


def train_qaoa_parameters(
    q,
    reps=3,
    seed=0,
    maxiter=150,
    restarts=3,
    shots=2048,
    noise_rate=0.0,
    save_path=None,
):
    """Phase 1 helper: optimize QAOA angles on local simulator and optionally serialize parameters."""
    res = run_qaoa(
        q,
        reps=reps,
        seed=seed,
        maxiter=maxiter,
        restarts=restarts,
        shots=shots,
        noise_rate=noise_rate,
    )
    if save_path:
        export_trained_parameters(res, reps=reps, filepath=save_path)
    return res


def _normalize_sim_result(
    q,
    sim_result,
    reps,
    seed,
    maxiter,
    restarts,
    shots,
    optimal_theta=None,
    optimal_gamma=None,
    optimal_beta=None,
):
    """Accept pre-trained parameters, a dict (facade run_qaoa), or a QAOAResult object."""
    pretrained_theta, resolved_reps = _resolve_pretrained_theta(
        reps=reps,
        optimal_theta=optimal_theta,
        optimal_gamma=optimal_gamma,
        optimal_beta=optimal_beta,
    )
    if pretrained_theta is not None:
        return {
            "E": energies(q),
            "theta": pretrained_theta,
            "reps": resolved_reps,
            "history": [],
            "nfev": 0,
        }
    if sim_result is None:
        return run_qaoa(q, reps=reps, seed=seed, maxiter=maxiter, restarts=restarts, shots=shots)
    if isinstance(sim_result, dict):
        return sim_result
    # Convert QAOAResult object to standard dictionary
    E = sim_result.all_energies if sim_result.all_energies is not None else energies(q)
    if getattr(sim_result, "optimal_theta", None):
        theta = np.asarray(sim_result.optimal_theta, dtype=float)
    else:
        theta = np.asarray(list(sim_result.optimal_beta) + list(sim_result.optimal_gamma), dtype=float)
    return {
        "E": E,
        "theta": theta,
        "reps": int(getattr(sim_result, "reps", len(theta) // 2)),
        "history": getattr(sim_result, "history", []),
        "nfev": getattr(sim_result, "nfev", 0),
    }


def run_qaoa_ibm(q, reps=2, seed=0, maxiter=150, restarts=3, shots=2048,
                 token=None, channel=None, instance=None, backend_name=None,
                 sim_result=None, backend=None,
                 optimal_theta=None, optimal_gamma=None, optimal_beta=None):
    """Bind trained QAOA parameters (optimising locally only if absent) and sample on IBM Quantum hardware."""
    sim = _normalize_sim_result(
        q, sim_result, reps, seed, maxiter, restarts, shots,
        optimal_theta=optimal_theta, optimal_gamma=optimal_gamma, optimal_beta=optimal_beta,
    )
    resolved_reps = int(sim.get("reps", len(sim["theta"]) // 2 if len(sim["theta"]) >= 2 else reps))
    n, E = len(q.Q), sim["E"]

    t0 = time.perf_counter()
    if backend is None:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        raw_tok = token or os.environ.get("IBM_QUANTUM_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN") or ""
        tok = raw_tok.strip() or None
        raw_inst = instance or os.environ.get("IBM_QUANTUM_INSTANCE") or ""
        inst = raw_inst.strip() or None
        resolved_channel = channel or ("ibm_quantum_platform" if tok else None)
        svc_kw = {k: v for k, v in [("channel", resolved_channel), ("token", tok), ("instance", inst)] if v}
        service = QiskitRuntimeService(**svc_kw)
        backend = (service.backend(backend_name.strip()) if backend_name and backend_name.strip()
                   else service.least_busy(operational=True, simulator=False, min_num_qubits=n))
        sampler = SamplerV2(mode=backend)
    else:
        try:
            from qiskit_ibm_runtime import SamplerV2
            sampler = SamplerV2(mode=backend)
        except ImportError:
            from qiskit.primitives import BackendSamplerV2
            sampler = BackendSamplerV2(backend=backend)

    isa_qc = build_bound_circuit(
        q,
        reps=resolved_reps,
        optimal_theta=sim["theta"],
        measure=True,
        backend=backend,
        optimization_level=3,
    )

    job = sampler.run([isa_qc], shots=shots)
    pub_res = job.result()[0]
    if hasattr(pub_res, "join_data"):
        counts = pub_res.join_data().get_counts()
    else:
        counts = pub_res.data.meas.get_counts()
    t_qpu = time.perf_counter() - t0

    p = np.zeros(2 ** n, dtype=float)
    for bitstr, cnt in counts.items():
        p[int(bitstr.replace(" ", ""), 2)] += cnt
    total = p.sum()
    if total > 0:
        p /= total

    samples = [int(bitstr.replace(" ", ""), 2) for bitstr in counts]
    dec = _decode_samples(q, E, p, samples)
    return dict(
        probs=p, E=E, expectation=float(p @ E), theta=sim["theta"],
        optimal_theta=[float(x) for x in sim["theta"]],
        optimal_gamma=[float(x) for x in sim["theta"][resolved_reps:]],
        optimal_beta=[float(x) for x in sim["theta"][:resolved_reps]],
        history=sim["history"], nfev=sim["nfev"], n_qubits=n, depth=isa_qc.depth(),
        reps=resolved_reps, time_s=t_qpu, backend_name=backend.name, job_id=job.job_id(),
        counts=counts, **dec
    )


def run_qaoa_qbraid(q, reps=2, seed=0, maxiter=150, restarts=3, shots=1000,
                    api_key=None, device_id="qbraid:qbraid:sim:qir-sv",
                    sim_result=None, device=None,
                    optimal_theta=None, optimal_gamma=None, optimal_beta=None):
    """Bind trained QAOA parameters (optimising locally only if absent) and sample on a qBraid device."""
    sim = _normalize_sim_result(
        q, sim_result, reps, seed, maxiter, restarts, shots,
        optimal_theta=optimal_theta, optimal_gamma=optimal_gamma, optimal_beta=optimal_beta,
    )
    resolved_reps = int(sim.get("reps", len(sim["theta"]) // 2 if len(sim["theta"]) >= 2 else reps))
    n, E = len(q.Q), sim["E"]

    t0 = time.perf_counter()
    if device is None:
        from qbraid.runtime import QbraidProvider
        key = api_key or os.environ.get("QBRAID_API_KEY") or None
        provider = QbraidProvider(api_key=key) if key else QbraidProvider()
        device = provider.get_device(device_id)

    max_shots = getattr(getattr(device, "profile", None), "max_shots", None)
    if max_shots is None and isinstance(getattr(device, "profile", None), dict):
        max_shots = device.profile.get("max_shots")
    if max_shots:
        shots = min(shots, int(max_shots))

    qc = build_bound_circuit(
        q,
        reps=resolved_reps,
        optimal_theta=sim["theta"],
        measure=True,
        backend=None,
        optimization_level=1,
    )

    job = device.run(qc, shots=shots)
    counts = job.result().data.get_counts()
    t_qpu = time.perf_counter() - t0

    p = np.zeros(2 ** n, dtype=float)
    for bitstr, cnt in counts.items():
        p[int(bitstr.replace(" ", ""), 2)] += cnt
    total = p.sum()
    if total > 0:
        p /= total

    samples = [int(bitstr.replace(" ", ""), 2) for bitstr in counts]
    dec = _decode_samples(q, E, p, samples)
    return dict(
        probs=p, E=E, expectation=float(p @ E), theta=sim["theta"],
        optimal_theta=[float(x) for x in sim["theta"]],
        optimal_gamma=[float(x) for x in sim["theta"][resolved_reps:]],
        optimal_beta=[float(x) for x in sim["theta"][:resolved_reps]],
        history=sim["history"], nfev=sim["nfev"], n_qubits=n, depth=qc.depth(),
        reps=resolved_reps, time_s=t_qpu, device_id=getattr(device, "id", device_id),
        job_id=job.id, counts=counts, **dec
    )
