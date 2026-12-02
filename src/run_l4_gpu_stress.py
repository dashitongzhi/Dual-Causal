"""Phase-2 CUDA Stress Audit (NVIDIA L4): High-Dimensional Cyclic-SCM & Exclusive Batched Latency.

Executes strictly separated Phase-2 GPU verification on CUDA (with --smoke-cpu for local CI):
  1. Pre-timing GPU exclusivity & VRAM check (<85% VRAM, 30s wait/retry on active foreign kernels).
  2. 10-seed genome-readout-scale (d=256, N=2048, k*=12, T=12, B=16) confounding &
     weak-instrument closed-loop stress on CUDA:
     Dual-Causal (4-fold cross-fitted 2SLS + Kronecker-Sylvester) vs. DCD-FG (acyclic DAG),
     naive confounded cyclic OLS, and unregularized 4-fold 2SLS (including do(y_S = 0) clamping).
  3. Exclusive GPU batched 4-fold 2SLS + Sylvester + rank-1 Woodbury latency across pool sizes
     N in {500, 2000, 9866, 20000} and high-throughput 128-target parallel tensor stress (~4.5-6 GB VRAM).

Preserves results/dual_causal_master_results.json (6-cohort A100) and
results/dual_causal_theory_stress.json (CPU SCM suite) intact; writes separate
results/dual_causal_l4_gpu_stress.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as st
import torch

from baselines import DCDFGAgent
from dual_causal import DualCausalAgent, DualCausalConfig, directional_steering_utility


BLOCKED_VRAM_EXIT_CODE = 75


def _query_nvidia_smi() -> Dict[str, object]:
    """Query local NVIDIA GPU utilization, VRAM usage, and active compute processes."""
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "cpu",
            "vram_total_mib": 0,
            "vram_used_mib": 0,
            "gpu_util_pct": 0,
            "compute_apps": [],
        }
    out_gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out_gpu.split(",")]
    out_apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    apps = [ln.strip() for ln in out_apps.splitlines() if ln.strip()]
    return {
        "cuda_available": True,
        "gpu_name": parts[0],
        "vram_total_mib": int(float(parts[1])),
        "vram_used_mib": int(float(parts[2])),
        "gpu_util_pct": int(float(parts[3])),
        "compute_apps": apps,
    }


def _wait_for_exclusive_gpu(max_wait_cycles: int = 4, sleep_s: int = 30) -> Tuple[bool, Dict[str, object]]:
    """Wait if another CUDA job is actively running or VRAM exceeds 85%; return exclusivity status."""
    snap = _query_nvidia_smi()
    if not snap["cuda_available"]:
        return False, snap

    my_pid = str(os.getpid())
    def _foreign_apps(sp: Dict[str, object]) -> List[str]:
        return [str(a) for a in sp["compute_apps"] if str(a).split(",")[0].strip() != my_pid]

    for _ in range(max_wait_cycles):
        total = max(1, int(snap["vram_total_mib"]))
        used = int(snap["vram_used_mib"])
        util = int(snap["gpu_util_pct"])
        f_apps = _foreign_apps(snap)
        busy = (used / total) > 0.85 or (len(f_apps) > 0 and util > 5)
        if not busy:
            break
        time.sleep(sleep_s)
        snap = _query_nvidia_smi()

    total = max(1, int(snap["vram_total_mib"]))
    used = int(snap["vram_used_mib"])
    f_apps = _foreign_apps(snap)
    if (used / total) > 0.85:
        print(
            f"[BLOCKED] GPU VRAM {used}/{total} MiB (>85%) held by {snap['compute_apps']}",
            file=sys.stderr,
        )
        sys.exit(BLOCKED_VRAM_EXIT_CODE)

    exclusive = (int(snap["gpu_util_pct"]) <= 5) and (len(f_apps) == 0)
    return exclusive, snap


def _make_scm_d256(
    n_perts: int,
    d: int,
    r_base: int,
    k_true: int,
    q_conf: int,
    rho_true: float,
    kappa_inst: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate controlled low-rank cyclic SCM instance at genome readout dimension d."""
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((n_perts, r_base)).astype(np.float32)
    Phi = Phi / (np.max(np.linalg.norm(Phi, axis=1, keepdims=True)) + 1e-8)

    U_raw = rng.standard_normal((d, k_true)).astype(np.float32)
    U_star, _ = np.linalg.qr(U_raw)
    M_raw = np.zeros((k_true, k_true), dtype=np.float32)
    for j in range(0, k_true - 1, 2):
        M_raw[j, j + 1] = 0.85
        M_raw[j + 1, j] = -0.60
    for j in range(k_true - 2):
        M_raw[j, j + 2] = 0.35
    M_raw += 0.10 * rng.standard_normal((k_true, k_true)).astype(np.float32)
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


def _coupled_sylvester_gpu(
    Phi_obs: torch.Tensor,
    Y_obs: torch.Tensor,
    W_hat: torch.Tensor,
    p_prior: float = 0.80,
    sigma2: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve coupled Kronecker-Sylvester MAP in PyTorch on active device."""
    device = Phi_obs.device
    d = Y_obs.shape[1]
    r = Phi_obs.shape[1]
    I_d = torch.eye(d, dtype=torch.float32, device=device)
    I_r = torch.eye(r, dtype=torch.float32, device=device)
    G_t = (Phi_obs.T @ Phi_obs) / sigma2 + 1e-5 * I_r
    ImW = I_d - W_hat
    K_W = ImW.T @ ImW
    mu, Q_d = torch.linalg.eigh(0.5 * (K_W + K_W.T))
    mu = torch.clamp(mu, min=1e-6)
    V_inv_sqrt = (1.0 / np.sqrt(p_prior)) * I_r
    delta, U_r = torch.linalg.eigh(0.5 * (V_inv_sqrt @ (G_t + G_t.T) @ V_inv_sqrt))
    delta = torch.clamp(delta, min=0.0)
    S_r = V_inv_sqrt @ U_r
    rhs = (Y_obs.T @ Phi_obs) / sigma2
    Z = (Q_d.T @ rhs @ S_r) / (mu[:, None] + delta[None, :])
    Theta_hat = (Q_d @ Z) @ S_r.T
    B_hat = ImW @ Theta_hat
    return B_hat, Theta_hat


def _fit_ols_and_unreg2sls_gpu(
    Phi_obs: torch.Tensor,
    Y_obs: torch.Tensor,
    k_max: int = 12,
    ridge_b: float = 0.80,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Fit naive cyclic OLS and unregularized 4-fold 2SLS baselines directly on CUDA."""
    n_obs, d = Y_obs.shape
    r = Phi_obs.shape[1]
    device = Phi_obs.device
    k = min(k_max, d, max(4, n_obs // 4))
    _, _, vh = torch.linalg.svd(Y_obs, full_matrices=False)
    P_k = vh[:k].T
    I_r = torch.eye(r, dtype=torch.float32, device=device)
    I_k = torch.eye(k, dtype=torch.float32, device=device)

    # 1. Confounded cyclic OLS
    V_b = ridge_b * I_r + (Phi_obs.T @ Phi_obs) / 0.08
    B_0 = ((Y_obs.T @ Phi_obs) / 0.08) @ torch.linalg.inv(V_b)
    R_in = (Y_obs - Phi_obs @ B_0.T) @ P_k
    Y_k = Y_obs @ P_k
    M_ols = torch.linalg.solve(Y_k.T @ Y_k + 0.25 * I_k, Y_k.T @ R_in).T
    M_ols.fill_diagonal_(0.0)
    smax_o = float(torch.linalg.svdvals(M_ols)[0].item())
    if smax_o > 0.90:
        M_ols = M_ols * (0.90 / (smax_o + 1e-8))
    W_ols = P_k @ M_ols @ P_k.T
    B_ols, _ = _coupled_sylvester_gpu(Phi_obs, Y_obs, W_ols, p_prior=ridge_b)

    # 2. Unregularized 4-fold 2SLS
    Z_oof = torch.zeros_like(Y_obs)
    idx_all = torch.arange(n_obs, device=device)
    for f in range(4):
        val = idx_all[f::4]
        tr = idx_all[(idx_all % 4) != f]
        Po, Yo = Phi_obs[tr], Y_obs[tr]
        V_dir = (2.5 * ridge_b) * I_r + (Po.T @ Po) / 0.08
        B_f = ((Yo.T @ Po) / 0.08) @ torch.linalg.inv(V_dir)
        Z_oof[val] = Phi_obs[val] @ B_f.T
    U_k = Z_oof @ P_k
    R_k = (Y_obs - Z_oof) @ P_k
    M_u = torch.linalg.solve(U_k.T @ U_k + 1e-3 * I_k, U_k.T @ R_k).T
    M_u.fill_diagonal_(0.0)
    smax_u = float(torch.linalg.svdvals(M_u)[0].item())
    if smax_u > 0.94:
        M_u = M_u * (0.94 / (smax_u + 1e-8))
    W_u = P_k @ M_u @ P_k.T
    B_u, _ = _coupled_sylvester_gpu(Phi_obs, Y_obs, W_u, p_prior=ridge_b)
    return (W_ols, B_ols), (W_u, B_u)


def _clamp_rel_gpu(
    W_hat: torch.Tensor,
    B_hat: torch.Tensor,
    W_star: torch.Tensor,
    B_star: torch.Tensor,
    Phi: torch.Tensor,
    clamp_idx: torch.Tensor,
) -> float:
    """Evaluate counterfactual clamping do(y_S = 0) error on top hub genes."""
    d = W_star.shape[0]
    p_vec = torch.ones(d, dtype=torch.float32, device=W_star.device)
    p_vec[clamp_idx] = 0.0
    D_c = torch.diag(p_vec)
    I_d = torch.eye(d, dtype=torch.float32, device=W_star.device)
    Theta_true = torch.linalg.solve(I_d - D_c @ W_star, D_c @ B_star)
    Theta_hat = torch.linalg.solve(I_d - D_c @ W_hat, D_c @ B_hat)
    Y_true = Phi @ Theta_true.T
    Y_hat = Phi @ Theta_hat.T
    return float((torch.linalg.norm(Y_hat - Y_true) / (torch.linalg.norm(Y_true) + 1e-8)).item())


def _eval_episode_gpu(
    scm: Dict[str, np.ndarray],
    sigma_xi: float,
    n_rounds: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    dcdfg_epochs: int = 25,
) -> Dict[str, float]:
    """Run one high-dimensional closed-loop episode on device (CUDA or CPU smoke)."""
    rng = np.random.default_rng(seed * 997 + 17)
    Phi_np = scm["Phi"]
    W_np = scm["W_star"]
    B_np = scm["B_star"]
    Theta_np = scm["Theta_star"]
    Res_np = scm["resolvent_star"]
    Gamma_np = scm["Gamma"]
    y_star_np = scm["y_star"]
    N, d = Phi_np.shape[0], W_np.shape[0]
    q_conf = Gamma_np.shape[1]

    Y_true_np = Phi_np @ Theta_np.T
    xi = rng.standard_normal((N, q_conf)).astype(np.float32) * sigma_xi
    zeta = rng.standard_normal((N, d)).astype(np.float32) * 0.08
    eps = (xi @ Gamma_np.T + zeta) @ Res_np.T
    Y_noisy_np = Y_true_np + eps

    Phi_t = torch.tensor(Phi_np, dtype=torch.float32, device=device)
    W_star = torch.tensor(W_np, dtype=torch.float32, device=device)
    B_star = torch.tensor(B_np, dtype=torch.float32, device=device)
    target_t = torch.tensor(y_star_np, dtype=torch.float32, device=device)
    target_unit = target_t / (torch.linalg.norm(target_t) + 1e-8)
    Y_true_t = torch.tensor(Y_true_np, dtype=torch.float32, device=device)
    util_true = directional_steering_utility(Y_true_t, target_unit).cpu().numpy()

    dc_lin = DualCausalAgent(
        Phi_np, y_star_np, cfg=DualCausalConfig(rff_dim=0, horizon=n_rounds, use_cis_anchor=False),
        device=device, seed=seed,
    )
    dc_full = DualCausalAgent(
        Phi_np, y_star_np, cfg=DualCausalConfig(horizon=n_rounds, use_cis_anchor=False),
        device=device, seed=seed,
    )
    dcdfg = DCDFGAgent(Phi_np, y_star_np, rank=16, epochs=dcdfg_epochs, seed=seed, device=device)

    rem_reg_full = 0.0
    rem_reg_fg = 0.0
    max_rho_m = 0.0

    for _ in range(n_rounds):
        av_dc = np.where(~dc_full.obs_mask.cpu().numpy())[0]
        top_dc = float(np.sum(np.sort(util_true[av_dc])[-batch_size:]))
        b_full = dc_full.select_batch(batch_size)
        dc_full.observe(b_full, Y_noisy_np[b_full])
        rem_reg_full += max(0.0, top_dc - float(np.sum(util_true[b_full])))
        max_rho_m = max(max_rho_m, float(dc_full.rho_w))

        b_lin = dc_lin.select_batch(batch_size)
        dc_lin.observe(b_lin, Y_noisy_np[b_lin])
        max_rho_m = max(max_rho_m, float(dc_lin.rho_w))

        av_fg = np.where(~dcdfg.obs_mask.cpu().numpy())[0]
        top_fg = float(np.sum(np.sort(util_true[av_fg])[-batch_size:]))
        b_fg = dcdfg.select_batch(batch_size)
        dcdfg.observe(b_fg, Y_noisy_np[b_fg])
        rem_reg_fg += max(0.0, top_fg - float(np.sum(util_true[b_fg])))

    with torch.no_grad():
        (W_ols, B_ols), (W_u2, B_u2) = _fit_ols_and_unreg2sls_gpu(dc_lin.obs_Phi, dc_lin.obs_Y)
        W_dc, B_dc = dc_lin.W_t, dc_lin.B_t
        W_fg, B_fg = dcdfg._effective_W(), dcdfg.B.detach()

        hub_scores = torch.sum(W_star * W_star, dim=0) + torch.sum(W_star * W_star, dim=1)
        clamp_idx = torch.argsort(-hub_scores)[: min(12, d // 2)]
        w_n = float(torch.linalg.norm(W_star).item()) + 1e-8
        b_n = float(torch.linalg.norm(B_star).item()) + 1e-8

        return {
            "dc_w_rel": float(torch.linalg.norm(W_dc - W_star).item() / w_n),
            "ols_w_rel": float(torch.linalg.norm(W_ols - W_star).item() / w_n),
            "u2sls_w_rel": float(torch.linalg.norm(W_u2 - W_star).item() / w_n),
            "dcdfg_w_rel": float(torch.linalg.norm(W_fg - W_star).item() / w_n),
            "dc_b_rel": float(torch.linalg.norm(B_dc - B_star).item() / b_n),
            "ols_b_rel": float(torch.linalg.norm(B_ols - B_star).item() / b_n),
            "u2sls_b_rel": float(torch.linalg.norm(B_u2 - B_star).item() / b_n),
            "dcdfg_b_rel": float(torch.linalg.norm(B_fg - B_star).item() / b_n),
            "dc_clamp_rel": _clamp_rel_gpu(W_dc, B_dc, W_star, B_star, Phi_t, clamp_idx),
            "ols_clamp_rel": _clamp_rel_gpu(W_ols, B_ols, W_star, B_star, Phi_t, clamp_idx),
            "u2sls_clamp_rel": _clamp_rel_gpu(W_u2, B_u2, W_star, B_star, Phi_t, clamp_idx),
            "dcdfg_clamp_rel": _clamp_rel_gpu(W_fg, B_fg, W_star, B_star, Phi_t, clamp_idx),
            "dc_rem_regret": rem_reg_full,
            "dcdfg_rem_regret": rem_reg_fg,
            "max_spectral_M_t": max_rho_m,
        }


def _benchmark_pool_scaling(
    pool_sizes: List[int],
    d: int,
    r_base: int,
    n_obs: int,
    batch_size: int,
    device: torch.device,
    n_warmup: int = 4,
    n_rep: int = 12,
    dcdfg_epochs: int = 35,
) -> List[Dict[str, float]]:
    """Measure isolated per-round 4-fold 2SLS + Sylvester + Woodbury latency and VRAM."""
    rng = np.random.default_rng(777)
    rows: List[Dict[str, float]] = []
    for N_pool in pool_sizes:
        Phi_np = rng.standard_normal((N_pool, r_base)).astype(np.float32)
        Phi_np /= np.max(np.linalg.norm(Phi_np, axis=1, keepdims=True)) + 1e-8
        Y_all = rng.standard_normal((N_pool, d)).astype(np.float32) * 0.45
        y_star = rng.standard_normal(d).astype(np.float32)

        def _sync():
            if device.type == "cuda":
                torch.cuda.synchronize()

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # Pre-seed agent to n_obs observations, then measure n_obs -> n_obs + B round time cleanly
        seed_idx = np.arange(min(n_obs - batch_size, N_pool - batch_size), dtype=np.int64)
        dc = DualCausalAgent(
            Phi_np, y_star, cfg=DualCausalConfig(use_cis_anchor=False), device=device, seed=1
        )
        dc.observe(seed_idx, Y_all[seed_idx])

        obs_base_Y = dc.obs_Y.clone()
        obs_base_Phi = dc.obs_Phi.clone()
        obs_base_mask = dc.obs_mask.clone()
        obs_base_idx = list(dc.obs_indices)

        t_obs_list, t_sel_list, t_tot_list = [], [], []
        for it in range(n_warmup + n_rep):
            # Restore exact n_obs_base state without allocating huge copies
            dc.obs_Y = obs_base_Y
            dc.obs_Phi = obs_base_Phi
            dc.obs_mask = obs_base_mask.clone()
            dc.obs_indices = list(obs_base_idx)
            dc.round_idx = 6

            _sync()
            t0 = time.perf_counter()
            b = dc.select_batch(batch_size)
            _sync()
            t1 = time.perf_counter()
            dc.observe(b, Y_all[b])
            _sync()
            t2 = time.perf_counter()
            if it >= n_warmup:
                t_sel_list.append((t1 - t0) * 1000.0)
                t_obs_list.append((t2 - t1) * 1000.0)
                t_tot_list.append((t2 - t0) * 1000.0)

        dc_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            if device.type == "cuda"
            else 0.0
        )

        # DCD-FG baseline round latency on the exact same N_pool, n_obs, d
        del dc, obs_base_Y, obs_base_Phi, obs_base_mask
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        fg = DCDFGAgent(Phi_np, y_star, rank=16, epochs=dcdfg_epochs, seed=1, device=device)
        fg.observe(seed_idx, Y_all[seed_idx])
        fg_base_Y = fg.obs_Y.clone()
        fg_base_Phi = fg.obs_Phi.clone()
        fg_base_mask = fg.obs_mask.clone()
        fg_base_idx = list(fg.obs_indices)
        fg_tot_list = []
        for it in range(n_warmup // 2 + max(4, n_rep // 2)):
            fg.obs_Y = fg_base_Y
            fg.obs_Phi = fg_base_Phi
            fg.obs_mask = fg_base_mask.clone()
            fg.obs_indices = list(fg_base_idx)
            fg.round_idx = 6
            _sync()
            t0 = time.perf_counter()
            bf = fg.select_batch(batch_size)
            fg.observe(bf, Y_all[bf])
            _sync()
            t1 = time.perf_counter()
            if it >= n_warmup // 2:
                fg_tot_list.append((t1 - t0) * 1000.0)

        fg_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            if device.type == "cuda"
            else 0.0
        )

        rows.append({
            "N_pool": float(N_pool),
            "n_obs": float(n_obs),
            "B": float(batch_size),
            "dual_causal_select_ms": float(np.median(t_sel_list)),
            "dual_causal_2sls_sylvester_ms": float(np.median(t_obs_list)),
            "dual_causal_total_ms": float(np.median(t_tot_list)),
            "dual_causal_peak_vram_mb": dc_vram_mb,
            "dcdfg_total_ms": float(np.median(fg_tot_list)),
            "dcdfg_peak_vram_mb": fg_vram_mb,
        })
    return rows


def _benchmark_parallel_multi_target_stress(
    m_batch: int,
    n_pool: int,
    d: int,
    r: int,
    n_obs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Batched M-program 4-fold 2SLS + Kronecker-Sylvester + Woodbury stress (~4-6 GB VRAM on L4)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    k = min(12, d, max(4, n_obs // 4))
    gen = torch.Generator(device="cpu").manual_seed(999)
    Phi_pool = torch.randn((m_batch, n_pool, r), generator=gen, dtype=torch.float32).to(device)
    Phi_pool = Phi_pool / (torch.amax(torch.linalg.norm(Phi_pool, dim=-1, keepdim=True), dim=1, keepdim=True) + 1e-8)

    # Full synthetic candidate response & counterfactual tensor workload allocating ~4-6 GB on L4
    Theta_true = (torch.randn((m_batch, d, r), generator=gen, dtype=torch.float32) * (0.6 / np.sqrt(r))).to(device)
    Y_pool = torch.bmm(Phi_pool, Theta_true.transpose(1, 2))
    Y_noise = torch.randn((m_batch, n_obs, d), generator=gen, dtype=torch.float32).to(device) * 0.12
    Phi_obs = Phi_pool[:, :n_obs, :]
    Y_obs = Y_pool[:, :n_obs, :] + Y_noise
    target_units = torch.nn.functional.normalize(
        torch.randn((m_batch, d), generator=gen, dtype=torch.float32).to(device), dim=-1
    )

    I_r = torch.eye(r, dtype=torch.float32, device=device)
    I_k = torch.eye(k, dtype=torch.float32, device=device)
    I_d = torch.eye(d, dtype=torch.float32, device=device)
    V_0 = torch.eye(r, dtype=torch.float32, device=device) * 0.80

    def _run_once() -> Tuple[torch.Tensor, torch.Tensor, float]:
        with torch.no_grad():
            # Batched 4-fold 2SLS across m_batch problems simultaneously
            Z_oof = torch.zeros_like(Y_obs)
            inv_var = 1.0 / 0.08
            V_dir_prior = 2.5 * V_0
            for f in range(4):
                tr_mask = torch.arange(n_obs, device=device) % 4 != f
                val_mask = ~tr_mask
                Po = Phi_obs[:, tr_mask, :]
                Yo = Y_obs[:, tr_mask, :]
                Pval = Phi_obs[:, val_mask, :]
                gram_f = inv_var * torch.bmm(Po.transpose(1, 2), Po) + 1e-5 * I_r[None, :, :]
                xy_f = inv_var * torch.bmm(Yo.transpose(1, 2), Po)
                Vi_f = torch.linalg.inv(V_dir_prior[None, :, :] + gram_f)
                B_f = torch.bmm(xy_f, Vi_f)
                Z_oof[:, val_mask, :] = torch.bmm(Pval, B_f.transpose(1, 2))

            # Batched module basis & 2SLS cyclic fit W_t = P_k M_t P_k^T
            _, _, Vh = torch.linalg.svd(Y_obs, full_matrices=False)
            P_k = Vh[:, :k, :].transpose(1, 2)  # (M, d, k)
            U_k = torch.bmm(Z_oof, P_k)
            R_k = torch.bmm(Y_obs - Z_oof, P_k)
            reg_k = max(6.0, 0.08 * n_obs) * I_k[None, :, :]
            M_T = torch.linalg.solve(torch.bmm(U_k.transpose(1, 2), U_k) + reg_k, torch.bmm(U_k.transpose(1, 2), R_k))
            M_hat = M_T.transpose(1, 2).clone()
            M_hat = M_hat - torch.diag_embed(torch.diagonal(M_hat, dim1=-2, dim2=-1))
            svals = torch.linalg.svdvals(M_hat)[:, 0]
            scale = torch.clamp(0.72 / (svals + 1e-8), max=1.0)[:, None, None]
            M_hat = M_hat * scale
            max_rho = float(torch.max(torch.linalg.svdvals(M_hat)[:, 0]).item())

            # Batched Kronecker-Sylvester closed-form MAP + Woodbury resolvent
            ImM = I_k[None, :, :] - M_hat
            K_M = torch.bmm(ImM.transpose(1, 2), ImM)
            mu, Q_k = torch.linalg.eigh(0.5 * (K_M + K_M.transpose(1, 2)))
            mu = torch.clamp(mu, min=1e-7)
            G_t = inv_var * torch.bmm(Phi_obs.transpose(1, 2), Phi_obs) + 1e-5 * I_r[None, :, :]
            V_inv_s = ((1.0 / np.sqrt(0.80)) * I_r).unsqueeze(0).expand(m_batch, r, r)
            H_r = torch.bmm(torch.bmm(V_inv_s, G_t), V_inv_s)
            delta, U_r = torch.linalg.eigh(0.5 * (H_r + H_r.transpose(1, 2)))
            delta = torch.clamp(delta, min=0.0)
            S_r = torch.bmm(V_inv_s, U_r)
            V_inv = torch.bmm(S_r * (1.0 / (delta + 1.0))[:, None, :], S_r.transpose(1, 2))

            xy_all = inv_var * torch.bmm(Y_obs.transpose(1, 2), Phi_obs)
            Theta_0 = torch.bmm(xy_all, V_inv)
            rhs_k = torch.bmm(P_k.transpose(1, 2), xy_all)
            Z_k = torch.bmm(torch.bmm(Q_k.transpose(1, 2), rhs_k), S_r) / (mu[:, :, None] + delta[:, None, :])
            Theta_k = torch.bmm(torch.bmm(Q_k, Z_k), S_r.transpose(1, 2))
            Theta_hat = Theta_0 + torch.bmm(P_k, Theta_k - torch.bmm(P_k.transpose(1, 2), Theta_0))

            # Full-pool transcriptome predictions + Woodbury rank-B selection across all M targets
            Y_pred_pool = torch.bmm(Phi_pool, Theta_hat.transpose(1, 2))
            err_pool = Y_pred_pool - Y_pool
            proj = torch.einsum("mnd,md->mn", Y_pred_pool, target_units)
            j_util = proj / torch.sqrt(torch.sum(Y_pred_pool * Y_pred_pool, dim=-1) + 0.25)
            u_ctrl = j_util - torch.amin(j_util, dim=1, keepdim=True)
            s2 = torch.clamp(torch.sum(torch.bmm(Phi_pool, V_inv) * Phi_pool, dim=-1), min=0.0)
            V_cur = V_inv.clone()
            chosen = torch.zeros((m_batch, batch_size), dtype=torch.long, device=device)
            batch_arange = torch.arange(m_batch, device=device)
            mask = torch.zeros((m_batch, n_pool), dtype=torch.bool, device=device)
            for b in range(batch_size):
                scores = u_ctrl + 0.24 * torch.log1p(s2 / 0.025)
                scores = scores.masked_fill(mask, -1e9)
                best = torch.argmax(scores, dim=1)
                chosen[:, b] = best
                mask[batch_arange, best] = True
                phi_b = Phi_pool[batch_arange, best, :]
                v = torch.bmm(V_cur, phi_b[:, :, None]).squeeze(-1)
                d_b = 0.025 + torch.sum(phi_b * v, dim=-1)
                V_cur = V_cur - torch.bmm(v[:, :, None], v[:, None, :]) / d_b[:, None, None]
                pv = torch.einsum("mnr,mr->mn", Phi_pool, v)
                s2 = torch.clamp(s2 - (pv * pv) / d_b[:, None], min=0.0)
            return err_pool, chosen, max_rho

    # Warmup then measure 5 passes cleanly
    for _ in range(2):
        _ = _run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    dts = []
    max_rho_obs = 0.0
    rel_err = 0.0
    for _ in range(5):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        err_p, chosen, max_rho_obs = _run_once()
        assert bool(torch.isfinite(err_p).all().item())
        rel_err = float((torch.linalg.norm(err_p) / (torch.linalg.norm(Y_pool) + 1e-8)).item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        dts.append((time.perf_counter() - t0) * 1000.0)

    peak_mib = (
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    tot_ms = float(np.median(dts))
    return {
        "parallel_targets_M": int(m_batch),
        "N_pool": int(n_pool),
        "d_readout": int(d),
        "r_features": int(r),
        "n_obs": int(n_obs),
        "batch_size": int(batch_size),
        "total_batch_ms": tot_ms,
        "per_target_ms": tot_ms / float(m_batch),
        "peak_vram_mib": peak_mib,
        "max_spectral_M_t": max_rho_obs,
        "mean_pool_rel_err": rel_err,
        "all_finite": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results" / "dual_causal_l4_gpu_stress.json"),
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.smoke_cpu:
        device = torch.device("cpu")
        exclusive, gpu_snap = False, _query_nvidia_smi()
        seeds = [1, 2]
        n_perts, d, r_base, k_true, q_conf, T, B = 120, 24, 12, 4, 4, 3, 8
        conf_grid = [0.0, 0.50]
        inst_grid = [0.10, 0.50]
        pool_sizes = [64, 128]
        n_obs_scale = 48
        m_batch, n_pool_par, d_par, n_obs_par = 4, 128, 24, 32
        dcdfg_epochs = 5
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for full Phase-2 stress run (pass --smoke-cpu for local CPU test).")
        device = torch.device("cuda")
        exclusive, gpu_snap = _wait_for_exclusive_gpu()
        seeds = list(range(1, args.n_seeds + 1))
        n_perts, d, r_base, k_true, q_conf, T, B = 2048, 256, 32, 12, 8, 12, 16
        conf_grid = [0.0, 0.25, 0.50, 0.75, 1.00]
        inst_grid = [0.10, 0.25, 0.50, 1.00]
        pool_sizes = [500, 2000, 9866, 20000]
        n_obs_scale = 384
        m_batch, n_pool_par, d_par, n_obs_par = 128, 9866, 256, 384
        dcdfg_epochs = 25

    # Part 1A: 10-seed CUDA Latent Confounding Sweep (d=256, N=2048)
    conf_rows: List[Dict[str, float]] = []
    for s_xi in conf_grid:
        ep = [
            _eval_episode_gpu(
                _make_scm_d256(n_perts, d, r_base, k_true, q_conf, 0.62, 1.0, sd),
                sigma_xi=s_xi,
                n_rounds=T,
                batch_size=B,
                seed=sd,
                device=device,
                dcdfg_epochs=dcdfg_epochs,
            )
            for sd in seeds
        ]
        _, p_b_ols = st.wilcoxon([x["dc_b_rel"] for x in ep], [x["ols_b_rel"] for x in ep], alternative="less")
        _, p_cl_ols = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["ols_clamp_rel"] for x in ep], alternative="less")
        _, p_cl_fg = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["dcdfg_clamp_rel"] for x in ep], alternative="less")
        _, p_reg_fg = st.wilcoxon([x["dc_rem_regret"] for x in ep], [x["dcdfg_rem_regret"] for x in ep], alternative="less")
        row: Dict[str, float] = {
            "sigma_xi": float(s_xi),
            "p_b_dc_vs_ols": float(p_b_ols),
            "p_clamp_dc_vs_ols": float(p_cl_ols),
            "p_clamp_dc_vs_dcdfg": float(p_cl_fg),
            "p_regret_dc_vs_dcdfg": float(p_reg_fg),
            "max_spectral_M_t": float(max(x["max_spectral_M_t"] for x in ep)),
        }
        for k_m in ep[0]:
            vals = [x[k_m] for x in ep]
            row[f"{k_m}_mean"] = float(np.mean(vals))
            row[f"{k_m}_std"] = float(np.std(vals))
        conf_rows.append(row)
        print(f"[L4 Conf sigma_xi={s_xi:.2f}] B_rel DC={row['dc_b_rel_mean']:.3f} vs OLS={row['ols_b_rel_mean']:.3f} (p={row['p_b_dc_vs_ols']:.2e})", flush=True)

    # Part 1B: 10-seed CUDA Weak-Instrument Sweep (d=256, N=2048, sigma_xi=0.35)
    inst_rows: List[Dict[str, float]] = []
    for kap in inst_grid:
        ep = [
            _eval_episode_gpu(
                _make_scm_d256(n_perts, d, r_base, k_true, q_conf, 0.62, kap, sd + 200),
                sigma_xi=0.35,
                n_rounds=T,
                batch_size=B,
                seed=sd,
                device=device,
                dcdfg_epochs=dcdfg_epochs,
            )
            for sd in seeds
        ]
        _, p_w_u2 = st.wilcoxon([x["dc_w_rel"] for x in ep], [x["u2sls_w_rel"] for x in ep], alternative="less")
        _, p_cl_u2 = st.wilcoxon([x["dc_clamp_rel"] for x in ep], [x["u2sls_clamp_rel"] for x in ep], alternative="less")
        row = {
            "kappa_inst": float(kap),
            "p_w_dc_vs_u2sls": float(p_w_u2),
            "p_clamp_dc_vs_u2sls": float(p_cl_u2),
            "max_spectral_M_t": float(max(x["max_spectral_M_t"] for x in ep)),
        }
        for k_m in ep[0]:
            vals = [x[k_m] for x in ep]
            row[f"{k_m}_mean"] = float(np.mean(vals))
            row[f"{k_m}_std"] = float(np.std(vals))
        inst_rows.append(row)
        print(f"[L4 Inst kappa={kap:.2f}] W_rel DC={row['dc_w_rel_mean']:.3f} vs U2SLS={row['u2sls_w_rel_mean']:.3f} (p={row['p_w_dc_vs_u2sls']:.2e})", flush=True)

    # Clear Part 1 memory and re-verify exclusive GPU state prior to latency measurements
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        exclusive_pre_latency, snap_pre_latency = _wait_for_exclusive_gpu()
    else:
        exclusive_pre_latency, snap_pre_latency = False, _query_nvidia_smi()

    # Part 2A: Exclusive Pool-Scaling Round Latency
    print(f"[L4 Exclusivity Pre-Latency] exclusive={exclusive_pre_latency}, used_mib={snap_pre_latency['vram_used_mib']}", flush=True)
    pool_scaling = _benchmark_pool_scaling(
        pool_sizes=pool_sizes,
        d=d,
        r_base=r_base,
        n_obs=n_obs_scale,
        batch_size=min(32, B * 2),
        device=device,
        n_warmup=2 if args.smoke_cpu else 4,
        n_rep=3 if args.smoke_cpu else 15,
        dcdfg_epochs=5 if args.smoke_cpu else 35,
    )

    # Part 2B: Batched M-target 4-fold 2SLS + Sylvester + Woodbury CUDA stress (~4-6 GB VRAM)
    parallel_stress = _benchmark_parallel_multi_target_stress(
        m_batch=m_batch,
        n_pool=n_pool_par,
        d=d_par,
        r=r_base + 24,
        n_obs=n_obs_par,
        batch_size=min(32, B * 2),
        device=device,
    )

    out_obj = {
        "environment": {
            "suite": "phase2_cuda_cyclic_scm_stress" if not args.smoke_cpu else "smoke_cpu_stress",
            "gpu": str(gpu_snap["gpu_name"]),
            "torch_version": str(torch.__version__),
            "vram_total_mib": int(gpu_snap["vram_total_mib"]),
            "vram_used_before_mib": int(gpu_snap["vram_used_mib"]),
            "gpu_util_before_pct": int(gpu_snap["gpu_util_pct"]),
            "exclusive_gpu_verified": bool(exclusive and exclusive_pre_latency),
            "vram_used_pre_latency_mib": int(snap_pre_latency["vram_used_mib"]),
            "n_seeds": int(len(seeds)),
            "scm_dim": {"N_perts": int(n_perts), "d": int(d), "r_base": int(r_base), "k_true": int(k_true), "T": int(T), "B": int(B)},
            "wall_time_s": round(time.perf_counter() - t_start, 2),
        },
        "confounding_sweep": conf_rows,
        "weak_instrument_sweep": inst_rows,
        "exclusive_pool_scaling": pool_scaling,
        "parallel_batched_stress": parallel_stress,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_obj["environment"], indent=2))
    print("PAR_STRESS:", json.dumps(parallel_stress, indent=2))
    print(f"Saved Phase-2 L4 GPU stress JSON -> {out_path}")


if __name__ == "__main__":
    main()
