"""Controlled ground-truth cyclic-SCM stress suite for Proposition 1 & Theorem 3 (Paper 8).

Evaluates 10-seed finite-sample causal identification, structural counterfactual clamping,
and closed-loop steering under:
  1. Unmeasured latent confounding: y = W* y + B* phi + Gamma xi + zeta, sigma_xi in {0, 0.25, 0.50, 0.75, 1.00}
  2. Weak-instrument regimes: signal scale kappa_inst in {0.10, 0.25, 0.50, 1.00} at sigma_xi = 0.35
  3. Horizon scaling: T in {4, 8, 12, 16, 24} (B = 8) verifying sublinear remaining-pool regret R_T^{nr} / (T B) -> 0

Outputs exact reproducibility logs to results/dual_causal_theory_stress.json (CPU controlled SCM suite,
strictly separated from results/dual_causal_master_results.json A100 Perturb-seq benchmark).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats as st
import torch

from baselines import DCDFGAgent
from dual_causal import DualCausalAgent, DualCausalConfig, directional_steering_utility_np


def _make_cyclic_scm_instance(
    n_perts: int = 320,
    d: int = 48,
    r_base: int = 24,
    k_true: int = 8,
    q_conf: int = 6,
    rho_true: float = 0.62,
    kappa_inst: float = 1.0,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Construct a ground-truth low-rank cyclic SCM with genuine feedback loops and confounder loadings."""
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((n_perts, r_base)).astype(np.float32)
    norms = np.linalg.norm(Phi, axis=1, keepdims=True)
    Phi = Phi / (np.max(norms) + 1e-8)

    G_u = rng.standard_normal((d, k_true)).astype(np.float32)
    U_star, _ = np.linalg.qr(G_u)
    M_raw = np.zeros((k_true, k_true), dtype=np.float32)
    for j in range(0, k_true - 1, 2):
        M_raw[j, j + 1] = 0.85
        M_raw[j + 1, j] = -0.60
    for j in range(k_true - 2):
        M_raw[j, j + 2] = 0.40
    M_raw += 0.12 * rng.standard_normal((k_true, k_true)).astype(np.float32)
    np.fill_diagonal(M_raw, 0.0)
    smax = float(np.linalg.svd(M_raw, compute_uv=False)[0]) + 1e-8
    M_star = (M_raw * (rho_true / smax)).astype(np.float32)
    W_star = (U_star @ M_star @ U_star.T).astype(np.float32)
    np.fill_diagonal(W_star, 0.0)
    s_w = float(np.linalg.svd(W_star, compute_uv=False)[0])
    if s_w > rho_true:
        W_star *= rho_true / s_w

    B_unit = (rng.standard_normal((d, r_base)) * (1.20 / np.sqrt(r_base))).astype(np.float32)
    B_star = (kappa_inst * B_unit).astype(np.float32)
    resolvent_star = np.linalg.inv(np.eye(d, dtype=np.float32) - W_star).astype(np.float32)
    Theta_star = (resolvent_star @ B_star).astype(np.float32)

    # Confounder aligned partly with active regulatory module U_star + ambient genes (creates endogenous OLS trap)
    Gamma_mod = U_star[:, : min(q_conf, k_true)] @ rng.standard_normal((min(q_conf, k_true), q_conf)).astype(np.float32)
    Gamma_amb = 0.35 * rng.standard_normal((d, q_conf)).astype(np.float32)
    Gamma = Gamma_mod + Gamma_amb
    Gamma *= np.sqrt(float(d)) / (float(np.linalg.norm(Gamma)) + 1e-8)

    w_t = rng.standard_normal(r_base).astype(np.float32)
    w_t /= float(np.linalg.norm(w_t)) + 1e-8
    y_star = resolvent_star @ (B_unit @ w_t)
    med_norm = max(0.5, float(np.median(np.linalg.norm(Phi @ (resolvent_star @ B_unit).T, axis=1))))
    y_star = (y_star * (med_norm / (float(np.linalg.norm(y_star)) + 1e-8))).astype(np.float32)

    return {
        "Phi": Phi,
        "W_star": W_star,
        "B_star": B_star,
        "Theta_star": Theta_star,
        "resolvent_star": resolvent_star,
        "Gamma": Gamma,
        "y_star": y_star,
    }


def _coupled_sylvester_solve_np(
    Phi_obs: np.ndarray,
    Y_obs: np.ndarray,
    W_hat: np.ndarray,
    p_prior: float = 0.80,
    sigma2: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve exact coupled Kronecker-Sylvester MAP min_Theta ||Y - Phi Theta^T||^2/(2 sigma2) + ||(I-W)Theta||_{V0}^2/2."""
    d = Y_obs.shape[1]
    r = Phi_obs.shape[1]
    G_t = (Phi_obs.T @ Phi_obs) / sigma2 + 1e-5 * np.eye(r, dtype=np.float64)
    V_0 = p_prior * np.eye(r, dtype=np.float64)
    ImW = np.eye(d, dtype=np.float64) - W_hat.astype(np.float64)
    K_W = ImW.T @ ImW
    mu, Q_d = np.linalg.eigh(0.5 * (K_W + K_W.T))
    mu = np.maximum(mu, 1e-6)
    V_inv_sqrt = (1.0 / np.sqrt(p_prior)) * np.eye(r, dtype=np.float64)
    delta, U_r = np.linalg.eigh(0.5 * (V_inv_sqrt @ (G_t + G_t.T) @ V_inv_sqrt))
    delta = np.maximum(delta, 0.0)
    S_r = V_inv_sqrt @ U_r
    rhs = (Y_obs.T.astype(np.float64) @ Phi_obs.astype(np.float64)) / sigma2
    Z = (Q_d.T @ rhs @ S_r) / (mu[:, None] + delta[None, :])
    Theta_hat = (Q_d @ Z @ S_r.T).astype(np.float32)
    B_hat = (ImW @ Theta_hat.astype(np.float64)).astype(np.float32)
    return B_hat, Theta_hat


def _fit_naive_cyclic_ols(
    Phi_obs: np.ndarray,
    Y_obs: np.ndarray,
    k_max: int = 12,
    ridge_b: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Endogenous in-sample cyclic OLS without 2SLS instruments (suffers confounding + simultaneity bias)."""
    n_obs, d = Y_obs.shape
    r = Phi_obs.shape[1]
    k = min(k_max, d, max(4, n_obs // 4))
    _, _, vt = np.linalg.svd(Y_obs, full_matrices=False)
    P_k = vt[:k].T

    V_b = ridge_b * np.eye(r, dtype=np.float32) + (Phi_obs.T @ Phi_obs) / 0.08
    B_0 = ((Y_obs.T @ Phi_obs) / 0.08) @ np.linalg.inv(V_b)
    R_in = (Y_obs - Phi_obs @ B_0.T) @ P_k
    Y_k = Y_obs @ P_k
    M_T = np.linalg.solve(Y_k.T @ Y_k + 0.25 * np.eye(k, dtype=np.float32), Y_k.T @ R_in)
    M_ols = M_T.T.astype(np.float32)
    np.fill_diagonal(M_ols, 0.0)
    smax = float(np.linalg.svd(M_ols, compute_uv=False)[0])
    if smax > 0.90:
        M_ols *= 0.90 / (smax + 1e-8)
    W_ols = (P_k @ M_ols @ P_k.T).astype(np.float32)
    B_ols, Theta_ols = _coupled_sylvester_solve_np(Phi_obs, Y_obs, W_ols, p_prior=ridge_b)
    return W_ols, B_ols, Theta_ols


def _fit_unreg_2sls(
    Phi_obs: np.ndarray,
    Y_obs: np.ndarray,
    k_max: int = 12,
    ridge_b: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unregularized 4-fold 2SLS (gamma -> 1e-3, no spectral cap or OOF gate) exposing weak-instrument blow-up."""
    n_obs, d = Y_obs.shape
    r = Phi_obs.shape[1]
    k = min(k_max, d, max(4, n_obs // 4))
    _, _, vt = np.linalg.svd(Y_obs, full_matrices=False)
    P_k = vt[:k].T

    Z_oof = np.zeros_like(Y_obs)
    idx_all = np.arange(n_obs)
    for f in range(4):
        val = idx_all[f::4]
        tr = idx_all[(idx_all % 4) != f]
        V_dir = (2.5 * ridge_b) * np.eye(r, dtype=np.float32) + (Phi_obs[tr].T @ Phi_obs[tr]) / 0.08
        B_f = ((Y_obs[tr].T @ Phi_obs[tr]) / 0.08) @ np.linalg.inv(V_dir)
        Z_oof[val] = Phi_obs[val] @ B_f.T

    U_k = Z_oof @ P_k
    R_k = (Y_obs - Z_oof) @ P_k
    M_T = np.linalg.solve(U_k.T @ U_k + 1e-3 * np.eye(k, dtype=np.float32), U_k.T @ R_k)
    M_hat = M_T.T.astype(np.float32)
    np.fill_diagonal(M_hat, 0.0)
    smax = float(np.linalg.svd(M_hat, compute_uv=False)[0])
    if smax > 0.94:
        M_hat *= 0.94 / (smax + 1e-8)
    W_u = (P_k @ M_hat @ P_k.T).astype(np.float32)
    B_u, Theta_u = _coupled_sylvester_solve_np(Phi_obs, Y_obs, W_u, p_prior=ridge_b)
    return W_u, B_u, Theta_u


def _structural_clamp_error(
    W_hat: np.ndarray,
    B_hat: np.ndarray,
    W_star: np.ndarray,
    B_star: np.ndarray,
    Phi: np.ndarray,
) -> float:
    """Counterfactual error under structural clamping do(y_S = 0) of top-6 feedback hub genes S."""
    d = W_star.shape[0]
    hub_scores = np.sum(W_star ** 2, axis=0) + np.sum(W_star ** 2, axis=1)
    clamp_genes = np.argsort(-hub_scores)[:6]
    P_clamp = np.ones(d, dtype=np.float32)
    P_clamp[clamp_genes] = 0.0
    D_c = np.diag(P_clamp)

    Theta_do_true = np.linalg.solve(np.eye(d, dtype=np.float32) - D_c @ W_star, D_c @ B_star)
    Theta_do_hat = np.linalg.solve(np.eye(d, dtype=np.float32) - D_c @ W_hat, D_c @ B_hat)
    Y_do_true = Phi @ Theta_do_true.T
    Y_do_hat = Phi @ Theta_do_hat.T
    return float(np.linalg.norm(Y_do_hat - Y_do_true) / (float(np.linalg.norm(Y_do_true)) + 1e-8))


def _eval_episode(
    scm: Dict[str, np.ndarray],
    sigma_xi: float,
    n_rounds: int,
    batch_size: int,
    seed: int,
) -> Dict[str, float]:
    """Run closed-loop Dual-Causal and compare structural identification, counterfactual clamping, & regret."""
    rng = np.random.default_rng(seed * 997 + 17)
    Phi = scm["Phi"]
    W_star = scm["W_star"]
    B_star = scm["B_star"]
    Theta_star = scm["Theta_star"]
    resolvent_star = scm["resolvent_star"]
    Gamma = scm["Gamma"]
    y_star = scm["y_star"]
    N, _ = Phi.shape
    d, q_conf = Gamma.shape

    Y_true = Phi @ Theta_star.T
    util_true = directional_steering_utility_np(Y_true, y_star)

    xi_all = rng.standard_normal((N, q_conf)).astype(np.float32) * sigma_xi
    zeta_all = rng.standard_normal((N, d)).astype(np.float32) * 0.08
    eps_endo = (xi_all @ Gamma.T + zeta_all) @ resolvent_star.T
    Y_noisy_all = Y_true + eps_endo

    dc_lin = DualCausalAgent(
        Phi, y_star, cfg=DualCausalConfig(rff_dim=0, horizon=n_rounds, use_cis_anchor=False),
        device=torch.device("cpu"), seed=seed,
    )
    dc_full = DualCausalAgent(
        Phi, y_star, cfg=DualCausalConfig(horizon=n_rounds, use_cis_anchor=False),
        device=torch.device("cpu"), seed=seed,
    )
    dcdfg = DCDFGAgent(Phi, y_star, epochs=20, seed=seed, device=torch.device("cpu"))

    rem_regret_full = 0.0
    rem_regret_dcdfg = 0.0

    for _ in range(n_rounds):
        avail_dc = np.where(~dc_full.obs_mask.cpu().numpy())[0]
        top_b_dc = float(np.sum(np.sort(util_true[avail_dc])[-batch_size:]))
        b_full = dc_full.select_batch(batch_size)
        dc_full.observe(b_full, Y_noisy_all[b_full])
        rem_regret_full += max(0.0, top_b_dc - float(np.sum(util_true[b_full])))

        b_lin = dc_lin.select_batch(batch_size)
        dc_lin.observe(b_lin, Y_noisy_all[b_lin])

        avail_fg = np.where(~dcdfg.obs_mask.cpu().numpy())[0]
        top_b_fg = float(np.sum(np.sort(util_true[avail_fg])[-batch_size:]))
        b_fg = dcdfg.select_batch(batch_size)
        dcdfg.observe(b_fg, Y_noisy_all[b_fg])
        rem_regret_dcdfg += max(0.0, top_b_fg - float(np.sum(util_true[b_fg])))

    obs_idx = np.array(dc_lin.obs_indices, dtype=np.int64)
    Phi_obs = Phi[obs_idx]
    Y_obs = Y_noisy_all[obs_idx]

    W_ols, B_ols, Theta_ols = _fit_naive_cyclic_ols(Phi_obs, Y_obs)
    W_u2sls, B_u2sls, Theta_u2sls = _fit_unreg_2sls(Phi_obs, Y_obs)
    W_dc = dc_lin.W_t.cpu().numpy()
    B_dc = dc_lin.B_t.cpu().numpy()
    Theta_dc = dc_lin.Theta_t.cpu().numpy()
    with torch.no_grad():
        W_fg = dcdfg._effective_W().cpu().numpy()
        B_fg = dcdfg.B.detach().cpu().numpy()

    w_norm = float(np.linalg.norm(W_star)) + 1e-8
    b_norm = float(np.linalg.norm(B_star)) + 1e-8
    th_norm = float(np.linalg.norm(Theta_star)) + 1e-8

    return {
        "dc_w_rel": float(np.linalg.norm(W_dc - W_star) / w_norm),
        "ols_w_rel": float(np.linalg.norm(W_ols - W_star) / w_norm),
        "u2sls_w_rel": float(np.linalg.norm(W_u2sls - W_star) / w_norm),
        "dcdfg_w_rel": float(np.linalg.norm(W_fg - W_star) / w_norm),
        "dc_b_rel": float(np.linalg.norm(B_dc - B_star) / b_norm),
        "ols_b_rel": float(np.linalg.norm(B_ols - B_star) / b_norm),
        "u2sls_b_rel": float(np.linalg.norm(B_u2sls - B_star) / b_norm),
        "dcdfg_b_rel": float(np.linalg.norm(B_fg - B_star) / b_norm),
        "dc_theta_rel": float(np.linalg.norm(Theta_dc - Theta_star) / th_norm),
        "ols_theta_rel": float(np.linalg.norm(Theta_ols - Theta_star) / th_norm),
        "u2sls_theta_rel": float(np.linalg.norm(Theta_u2sls - Theta_star) / th_norm),
        "dc_clamp_rel": _structural_clamp_error(W_dc, B_dc, W_star, B_star, Phi),
        "ols_clamp_rel": _structural_clamp_error(W_ols, B_ols, W_star, B_star, Phi),
        "u2sls_clamp_rel": _structural_clamp_error(W_u2sls, B_u2sls, W_star, B_star, Phi),
        "dcdfg_clamp_rel": _structural_clamp_error(W_fg, B_fg, W_star, B_star, Phi),
        "dc_rem_regret": rem_regret_full,
        "dcdfg_rem_regret": rem_regret_dcdfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results" / "dual_causal_theory_stress.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = list(range(1, args.n_seeds + 1))

    # 1. Latent Confounding Sweep (sigma_xi in {0.0, 0.25, 0.50, 0.75, 1.00})
    conf_grid = [0.0, 0.25, 0.50, 0.75, 1.00]
    conf_rows: List[Dict[str, float]] = []
    for s_xi in conf_grid:
        ep = [
            _eval_episode(_make_cyclic_scm_instance(kappa_inst=1.0, seed=sd), sigma_xi=s_xi, n_rounds=12, batch_size=16, seed=sd)
            for sd in seeds
        ]
        _, p_b_ols = st.wilcoxon([x["dc_b_rel"] for x in ep], [x["ols_b_rel"] for x in ep], alternative="less")
        _, p_cl_ols = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["ols_clamp_rel"] for x in ep], alternative="less")
        _, p_cl_fg = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["dcdfg_clamp_rel"] for x in ep], alternative="less")
        row: Dict[str, float] = {
            "sigma_xi": s_xi,
            "p_b_dc_vs_ols": float(p_b_ols),
            "p_clamp_dc_vs_ols": float(p_cl_ols),
            "p_clamp_dc_vs_dcdfg": float(p_cl_fg),
        }
        for k in ep[0]:
            vals = [x[k] for x in ep]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        conf_rows.append(row)

    # 2. Weak-Instrument Sweep (kappa_inst in {0.10, 0.25, 0.50, 1.00} at sigma_xi = 0.35)
    inst_grid = [0.10, 0.25, 0.50, 1.00]
    inst_rows: List[Dict[str, float]] = []
    for kap in inst_grid:
        ep = [
            _eval_episode(_make_cyclic_scm_instance(kappa_inst=kap, seed=sd), sigma_xi=0.35, n_rounds=12, batch_size=16, seed=sd)
            for sd in seeds
        ]
        _, p_w_u2 = st.wilcoxon([x["dc_w_rel"] for x in ep], [x["u2sls_w_rel"] for x in ep], alternative="less")
        _, p_cl_u2 = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["u2sls_clamp_rel"] for x in ep], alternative="less")
        row = {
            "kappa_inst": kap,
            "p_w_dc_vs_u2sls": float(p_w_u2),
            "p_clamp_dc_vs_u2sls": float(p_cl_u2),
        }
        for k in ep[0]:
            vals = [x[k] for x in ep]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        inst_rows.append(row)

    # 3. Horizon Scaling (T in {4, 8, 12, 16, 24}, B = 8, N = 400, sigma_xi = 0.25)
    hor_grid = [4, 8, 12, 16, 24]
    hor_rows: List[Dict[str, float]] = []
    for T_h in hor_grid:
        ep = [
            _eval_episode(
                _make_cyclic_scm_instance(n_perts=400, kappa_inst=1.0, seed=sd + 100),
                sigma_xi=0.25,
                n_rounds=T_h,
                batch_size=8,
                seed=sd,
            )
            for sd in seeds
        ]
        regs = [x["dc_rem_regret"] for x in ep]
        fg_regs = [x["dcdfg_rem_regret"] for x in ep]
        per_step = [r / float(T_h * 8) for r in regs]
        norm_sqrt = [r / float(np.sqrt(T_h * 8 * np.log(1.0 + T_h * 8))) for r in regs]
        hor_rows.append({
            "T": float(T_h),
            "B": 8.0,
            "cum_rem_regret_mean": float(np.mean(regs)),
            "cum_rem_regret_std": float(np.std(regs)),
            "dcdfg_rem_regret_mean": float(np.mean(fg_regs)),
            "per_query_regret_mean": float(np.mean(per_step)),
            "per_query_regret_std": float(np.std(per_step)),
            "norm_sqrt_T_ratio_mean": float(np.mean(norm_sqrt)),
        })

    out_obj = {
        "environment": {
            "suite": "controlled_cyclic_scm_stress",
            "device": "cpu",
            "n_seeds": args.n_seeds,
            "wall_time_s": round(time.perf_counter() - t0, 2),
        },
        "confounding_sweep": conf_rows,
        "weak_instrument_sweep": inst_rows,
        "horizon_scaling": hor_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"Saved controlled SCM stress suite ({out_obj['environment']['wall_time_s']}s) -> {out_path}")
    for r in conf_rows:
        print(
            f"  [Conf sigma_xi={r['sigma_xi']:.2f}] B_rel: DC={r['dc_b_rel_mean']:.3f}, OLS={r['ols_b_rel_mean']:.3f}, U2SLS={r['u2sls_b_rel_mean']:.3f}, FG={r['dcdfg_b_rel_mean']:.3f} | "
            f"Clamp: DC={r['dc_clamp_rel_mean']:.3f}, OLS={r['ols_clamp_rel_mean']:.3f}, U2SLS={r['u2sls_clamp_rel_mean']:.3f}, FG={r['dcdfg_clamp_rel_mean']:.3f} (p_ols={r['p_clamp_dc_vs_ols']:.2e})"
        )
    for r in inst_rows:
        print(
            f"  [Inst kappa={r['kappa_inst']:.2f}] W_rel: DC={r['dc_w_rel_mean']:.3f}, OLS={r['ols_w_rel_mean']:.3f}, U2SLS={r['u2sls_w_rel_mean']:.3f} | "
            f"Clamp: DC={r['dc_clamp_rel_mean']:.3f}, OLS={r['ols_clamp_rel_mean']:.3f}, U2SLS={r['u2sls_clamp_rel_mean']:.3f} (p_u2={r['p_clamp_dc_vs_u2sls']:.2e})"
        )
    for r in hor_rows:
        print(
            f"  [Horizon T={int(r['T']):2d}] rem_regret={r['cum_rem_regret_mean']:.2f} (FG={r['dcdfg_rem_regret_mean']:.2f}), "
            f"per_query={r['per_query_regret_mean']:.4f}, R/sqrt(TB ln TB)={r['norm_sqrt_T_ratio_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
