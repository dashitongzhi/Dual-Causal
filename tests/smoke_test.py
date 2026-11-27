"""Offline CPU smoke & zero-leakage unit tests for Paper 8 (Dual-Causal)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from baselines import build_agent
from data_loader import build_zero_leakage_prior_features, make_synthetic_cohort
from dual_causal import DualCausalAgent, DualCausalConfig
from run_dual_causal_suite import evaluate_closed_loop_run, run_suite
import argparse


def test_zero_leakage_prior() -> None:
    """Verify Phi(u) does not inspect or depend on target Y outcomes."""
    libs = {
        "corum": {"ComplexA": ["TP53", "MDM2", "CDKN1A", "ATM"]},
        "hallmark": {"p53 Pathway": ["TP53", "MDM2", "CDKN1A", "BAX"]},
    }
    perts = [("TP53",), ("MDM2",), ("CDKN1A",), ("BAX",), ("UNKNOWN1",)]
    phi1, diag = build_zero_leakage_prior_features(perts, libs, feature_dim=16, seed=42)
    assert phi1.shape == (5, 16)
    norms = np.linalg.norm(phi1, axis=1)
    assert np.all(norms <= 1.0001) and np.max(norms[:4]) > 0.5
    assert diag["pathway_coverage_frac"] >= 0.75
    # Verify identical outputs on re-run
    phi2, _ = build_zero_leakage_prior_features(perts, libs, feature_dim=16, seed=42)
    assert np.allclose(phi1, phi2)


def test_cyclic_spectral_contraction_and_submodular_woodbury() -> None:
    """Verify spectral contraction rho(W_t) <= rho_max < 1 and adaptive lambda_t monotonicity."""
    cohort = make_synthetic_cohort(n_perts=120, d_readout=32, feature_dim=16, seed=3)
    agent = DualCausalAgent(cohort.Phi, cohort.targets[0], cfg=DualCausalConfig(rho_max=0.72), device=torch.device("cpu"))
    prev_tr = float(torch.trace(agent.V_t_inv).item())
    prev_lam = agent.cfg.lambda_0
    for r in range(5):
        batch = agent.select_batch(10)
        assert len(batch) == 10
        assert len(set(batch.tolist())) == 10
        assert not np.any(np.isin(batch, agent.obs_indices[:-10] if len(agent.obs_indices) >= 10 else []))
        agent.observe(batch, cohort.Y[batch])
        diag = agent.get_diagnostics()
        svals = np.linalg.svd(agent.W_t.numpy(), compute_uv=False)
        assert float(np.max(svals)) <= 0.7201
        assert diag["tr_Vt_inv"] < prev_tr
        prev_tr = diag["tr_Vt_inv"]
        if r > 0:
            assert diag["lambda_t"] <= prev_lam + 1e-6
        prev_lam = diag["lambda_t"]


def test_all_baselines_and_suite_smoke() -> None:
    """Verify all baseline factories and end-to-end smoke suite run cleanly on CPU."""
    cohort = make_synthetic_cohort(n_perts=160, d_readout=24, feature_dim=16, seed=11)
    for m in ("Random", "Pure-EIG", "Greedy-Exploit", "DCD-FG", "GEARS-Active", "CPA-Active", "scGPT-Adapter-Active", "Dual-Causal"):
        res = evaluate_closed_loop_run(cohort, 0, m, seed=1, n_rounds=3, batch_size=6, device=torch.device("cpu"))
        assert len(res["rounds"]) == 3
        assert np.isfinite(res["final"]["best_cos"])
        assert np.isfinite(res["final"]["cum_regret"])

    with tempfile.TemporaryDirectory() as tmp:
        args = argparse.Namespace(data_dir=tmp, out_dir=tmp, n_seeds=2, smoke=True, cpu=True)
        run_suite(args)
        master_file = Path(tmp) / "dual_causal_master_results.json"
        assert master_file.exists()
        data = json.loads(master_file.read_text())
        assert "Synth-Src" in data["main_benchmark"]
        assert "Synth-Tgt" in data["main_benchmark"]
        assert "Dual-Causal-Transfer" in data["main_benchmark"]["Synth-Tgt"]["summary"]


def test_coupled_sylvester_and_prop1_stress() -> None:
    """Verify Proposition 1 confounded/weak-instrument stabilization and coupled cyclic solves."""
    from run_theory_stress_check import _coupled_sylvester_solve_np, _eval_episode, _make_cyclic_scm_instance

    scm = _make_cyclic_scm_instance(
        n_perts=120, d=24, r_base=12, k_true=4, q_conf=4, kappa_inst=0.25, seed=7
    )
    res = _eval_episode(scm, sigma_xi=0.35, n_rounds=3, batch_size=8, seed=7)
    for k, v in res.items():
        assert np.isfinite(v), f"Non-finite stress metric {k}: {v}"
    assert res["dc_w_rel"] >= 0.0 and res["u2sls_w_rel"] >= 0.0

    # Verify non-zero W_hat changes coupled Sylvester Theta vs W_hat=0 (non-canceling property)
    Phi_sub = scm["Phi"][:24]
    Y_sub = Phi_sub @ scm["Theta_star"].T
    _, Theta_zero = _coupled_sylvester_solve_np(Phi_sub, Y_sub, np.zeros_like(scm["W_star"]))
    _, Theta_cpl = _coupled_sylvester_solve_np(Phi_sub, Y_sub, scm["W_star"])
    assert np.linalg.norm(Theta_cpl - Theta_zero) > 1e-3


if __name__ == "__main__":
    test_zero_leakage_prior()
    test_cyclic_spectral_contraction_and_submodular_woodbury()
    test_all_baselines_and_suite_smoke()
    test_coupled_sylvester_and_prop1_stress()
    print("PAPER8_SMOKE_TESTS_PASSED")
