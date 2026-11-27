"""Full multi-cohort GPU experiment suite for Paper 8 (Dual-Causal).

Runs:
  1. Main 6-cohort closed-loop benchmark (K562-GWPS, RPE1-Ess, K562-Ess, Jurkat-Ess, HepG2-Ess, Norman-Combo)
  2. Component ablations (FixedLambda, NoSubmodular, DAGOnly, NoEIG)
  3. Cross-cell-line causal transfer (K562-Ess -> RPE1-Ess, Jurkat-Ess, HepG2-Ess) & rewiring diagnostics
  4. Theorem 1 & 2 diagnostics (posterior contraction, 95% CI coverage, cyclic spectrum, GPU scaling)
  5. Paired Wilcoxon signed-rank + Benjamini-Hochberg FDR statistical verification
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import pickle
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as st
import torch

from baselines import build_agent
from data_loader import (
    CohortData,
    load_enrichr_libraries,
    load_nadig_cohort,
    load_norman_cohort,
    load_replogle_cohort,
    make_synthetic_cohort,
)
from dual_causal import DualCausalAgent, DualCausalConfig, directional_steering_utility_np


def _atomic_write_json(path: Path, obj: object, indent: Optional[int] = None) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent)
    tmp.replace(path)


def _atomic_write_pickle(path: Path, obj: object) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _load_cohort_uncached(
    cname: str,
    data_dir: Path,
    enrichr_libs: Dict[str, List[str]],
) -> CohortData:
    if cname == "K562-Ess":
        return load_replogle_cohort("k562_ess", data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    if cname == "RPE1-Ess":
        return load_replogle_cohort("rpe1_ess", data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    if cname == "K562-GWPS":
        return load_replogle_cohort("k562_gwps", data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    if cname == "Norman-Combo":
        return load_norman_cohort(data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    if cname == "Jurkat-Ess":
        return load_nadig_cohort("jurkat", data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    if cname == "HepG2-Ess":
        return load_nadig_cohort("hepg2", data_dir, enrichr_libs, d_readout=256, feature_dim=32)
    raise ValueError(f"Unknown cohort: {cname}")


def _prep_shm_worker(args_tuple: Tuple[str, str, str, Dict[str, List[str]]]) -> Tuple[str, int, float]:
    cname, data_dir_str, shm_dir_str, enrichr_libs = args_tuple
    print(f"  [PREP_SHM START] {cname}...", flush=True)
    t0 = time.perf_counter()
    shm_p = Path(shm_dir_str) / f"{cname}.pkl"
    c_obj = _load_cohort_uncached(cname, Path(data_dir_str), enrichr_libs)
    _atomic_write_pickle(shm_p, c_obj)
    return cname, int(c_obj.n_cells_total), time.perf_counter() - t0


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.zeros(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = min(prev, pvals[idx] * m / float(rank))
        q[idx] = val
        prev = val
    return [float(x) for x in np.clip(q, 0.0, 1.0)]


def _cosine_vec(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    b_norm = float(np.linalg.norm(b)) + 1e-8
    a_norms = np.linalg.norm(A, axis=1) + 1e-8
    return (A @ b) / (a_norms * b_norm)


def _pearson_flat(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel().astype(np.float64)
    yp = y_pred.ravel().astype(np.float64)
    yt_c = yt - np.mean(yt)
    yp_c = yp - np.mean(yp)
    denom = float(np.linalg.norm(yt_c) * np.linalg.norm(yp_c))
    if denom < 1e-10:
        return 0.0
    return float(np.dot(yt_c, yp_c) / denom)


def _r2_flat(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel().astype(np.float64)
    yp = y_pred.ravel().astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) + 1e-10
    return float(1.0 - ss_res / ss_tot)


def evaluate_closed_loop_run(
    cohort: CohortData,
    target_idx: int,
    method: str,
    seed: int,
    n_rounds: int,
    batch_size: int,
    device: torch.device,
    initial_obs_indices: Optional[np.ndarray] = None,
    candidate_mask: Optional[np.ndarray] = None,
    source_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    agent_cfg_override: Optional[DualCausalConfig] = None,
) -> Dict[str, object]:
    """Run one complete closed-loop discovery & intervention episode with noisy observations."""
    rng = np.random.default_rng(seed * 1009 + target_idx * 37)
    y_star = cohort.targets[target_idx]
    y_star_norm = float(np.linalg.norm(y_star)) + 1e-8

    if device.type == "cuda" and getattr(cohort, "_y_gpu_dev", None) != str(device):
        cohort._y_gpu = torch.as_tensor(cohort.Y, dtype=torch.float32, device=device)
        cohort._y_gpu_dev = str(device)
    y_gpu = getattr(cohort, "_y_gpu", None) if device.type == "cuda" else None

    # Pool filtering (e.g. Norman-Combo restricts active search to combo perturbations after single warm-start)
    if candidate_mask is not None:
        pool_idx = np.where(candidate_mask)[0]
    else:
        pool_idx = np.arange(len(cohort.pert_names))

    # Ground-truth alignment & bounded directional steering utility J(y; y*)
    Y_pool = cohort.Y[pool_idx]
    cos_all = _cosine_vec(cohort.Y, y_star)
    rel_err_all = np.linalg.norm(cohort.Y - y_star[None, :], axis=1) / y_star_norm
    util_all = directional_steering_utility_np(cohort.Y, y_star)

    pool_cos = cos_all[pool_idx]
    pool_util = util_all[pool_idx]
    u_star_util = float(np.max(pool_util))
    u_star_cos = float(np.max(pool_cos))
    # Top-10 ground-truth causal hits in the active pool
    top_k_pool = min(10, len(pool_idx))
    top10_global_set = set(int(pool_idx[i]) for i in np.argsort(-pool_util)[:top_k_pool])
    top20_global_set = set(int(pool_idx[i]) for i in np.argsort(-pool_util)[: min(20, len(pool_idx))])

    if agent_cfg_override is not None and method == "Dual-Causal":
        cfg_eff = replace(agent_cfg_override, horizon=n_rounds)
        agent = DualCausalAgent(
            cohort.Phi, y_star, cfg=cfg_eff, device=device, source_state=source_state,
            seed=seed, pert_in_readout=cohort.pert_in_readout, readout_genes=cohort.readout_genes,
        )
    else:
        agent = build_agent(
            method, cohort.Phi, y_star, seed=seed, device=device, source_state=source_state,
            pert_in_readout=cohort.pert_in_readout, horizon=n_rounds, readout_genes=cohort.readout_genes,
        )

    # Mark non-pool items as already masked out if restricted, or feed initial warm-start observations
    if candidate_mask is not None:
        non_pool = np.where(~candidate_mask)[0]
        if initial_obs_indices is not None and len(initial_obs_indices) > 0:
            noise = rng.standard_normal(cohort.Y[initial_obs_indices].shape).astype(np.float32) * cohort.Y_se[initial_obs_indices]
            agent.observe(initial_obs_indices, cohort.Y[initial_obs_indices] + noise)
            # Ensure round_idx starts fresh for active combo phase
            agent.round_idx = 0
        # Mask any remaining non-pool indices from selection
        non_pool_t = torch.as_tensor(non_pool, dtype=torch.long, device=device)
        agent.obs_mask[non_pool_t] = True

    active_obs: List[int] = []
    cum_regret = 0.0
    round_logs: List[Dict[str, float]] = []

    t0_total = time.perf_counter()
    for r in range(n_rounds):
        t_sel0 = time.perf_counter()
        batch = agent.select_batch(batch_size)
        sel_ms = (time.perf_counter() - t_sel0) * 1000.0
        batch = np.asarray(batch, dtype=np.int64)
        if len(batch) == 0:
            break

        # Noisy biological measurement outcome
        noise = rng.standard_normal(cohort.Y[batch].shape).astype(np.float32) * cohort.Y_se[batch]
        y_obs = cohort.Y[batch] + noise

        t_obs0 = time.perf_counter()
        agent.observe(batch, y_obs)
        obs_ms = (time.perf_counter() - t_obs0) * 1000.0

        active_obs.extend(int(i) for i in batch)
        # Regret over active queried perturbations
        step_regret = float(np.sum(u_star_util - util_all[batch]))
        cum_regret += max(0.0, step_regret)

        best_cos = float(np.max(cos_all[active_obs]))
        best_util = float(np.max(util_all[active_obs]))
        mean_batch_util = float(np.mean(util_all[batch]))
        min_rel_err = float(np.min(rel_err_all[active_obs]))
        hits_10 = len(set(active_obs) & top10_global_set) / float(max(1, len(top10_global_set)))
        hits_20 = len(set(active_obs) & top20_global_set) / float(max(1, len(top20_global_set)))

        # Held-out evaluation on unobserved pool items
        unseen = np.array([int(i) for i in pool_idx if int(i) not in set(active_obs)], dtype=np.int64)
        if len(unseen) >= 10:
            if y_gpu is not None and hasattr(agent, "predict_gpu"):
                with torch.no_grad():
                    unseen_t = torch.as_tensor(unseen, dtype=torch.long, device=device)
                    pred_t, std_t = agent.predict_gpu(unseen_t)
                    y_u = y_gpu[unseen_t]
                    y_flat = y_u.reshape(-1)
                    p_flat = pred_t.reshape(-1)
                    diff = y_flat - p_flat
                    ss_res = torch.sum(diff * diff)
                    y_c = y_flat - torch.mean(y_flat)
                    ss_tot = torch.sum(y_c * y_c) + 1e-10
                    r2_t = 1.0 - ss_res / ss_tot
                    p_c = p_flat - torch.mean(p_flat)
                    denom = torch.sqrt(torch.sum(y_c * y_c) * torch.sum(p_c * p_c))
                    pear_t = torch.where(
                        denom > 1e-10,
                        torch.sum(y_c * p_c) / torch.clamp(denom, min=1e-10),
                        torch.zeros_like(denom),
                    )
                    ci95_t = torch.mean((torch.abs(diff) <= 1.96 * (std_t.reshape(-1) + 1e-8)).to(torch.float32))
                    r2_out, pearson_out, ci95_cov = [
                        float(x) for x in torch.stack([r2_t, pear_t, ci95_t]).cpu().tolist()
                    ]
            else:
                pred_mean, pred_std = agent.predict(unseen)
                y_unseen = cohort.Y[unseen]
                r2_out = _r2_flat(y_unseen, pred_mean)
                pearson_out = _pearson_flat(y_unseen, pred_mean)
                z = np.abs(y_unseen - pred_mean) / (pred_std + 1e-8)
                ci95_cov = float(np.mean(z <= 1.96))
        else:
            r2_out, pearson_out, ci95_cov = 0.0, 0.0, 0.95

        rec: Dict[str, float] = {
            "round": float(r + 1),
            "n_queried": float(len(active_obs)),
            "best_cos": best_cos,
            "best_util": best_util,
            "mean_batch_util": mean_batch_util,
            "oracle_cos": u_star_cos,
            "oracle_util": u_star_util,
            "min_rel_err": min_rel_err,
            "top10_recall": hits_10,
            "top20_recall": hits_20,
            "cum_regret": cum_regret,
            "heldout_r2": r2_out,
            "heldout_pearson": pearson_out,
            "ci95_cov": ci95_cov,
            "select_ms": sel_ms,
            "observe_ms": obs_ms,
        }
        if isinstance(agent, DualCausalAgent):
            rec.update(agent.get_diagnostics())
        round_logs.append(rec)

    wall_s = time.perf_counter() - t0_total
    # Capture top-5 discovered regulators in active_obs
    obs_arr = np.array(active_obs, dtype=np.int64)
    obs_sorted = obs_arr[np.argsort(-cos_all[obs_arr])[:5]]
    top_discovered = [
        {
            "pert": cohort.pert_names[int(i)],
            "pert_idx": int(i),
            "cos": float(cos_all[int(i)]),
            "rel_err": float(rel_err_all[int(i)]),
        }
        for i in obs_sorted
    ]
    oracle_pool_idx = int(pool_idx[int(np.argmax(pool_cos))])

    final = round_logs[-1] if round_logs else {}
    return {
        "cohort": cohort.name,
        "target_idx": target_idx,
        "target_name": cohort.target_names[target_idx],
        "method": method,
        "seed": seed,
        "wall_s": wall_s,
        "final": final,
        "rounds": round_logs,
        "top_discovered": top_discovered,
        "oracle_idx": oracle_pool_idx,
        "oracle_pert": cohort.pert_names[oracle_pool_idx],
    }


def fit_source_operator(
    cohort: CohortData, device: torch.device, max_samples: int = 2000
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Fit full Matrix-Normal causal operator on a source cell line for cross-cell-line transfer."""
    agent = DualCausalAgent(
        cohort.Phi, cohort.targets[0], cfg=DualCausalConfig(), device=device,
        seed=42, pert_in_readout=cohort.pert_in_readout, readout_genes=cohort.readout_genes,
    )
    N = len(cohort.pert_names)
    idx = np.arange(N) if N <= max_samples else np.random.default_rng(42).choice(N, size=max_samples, replace=False)
    agent.observe(idx, cohort.Y[idx])
    th, vp = agent.export_state()
    return th, vp, list(cohort.readout_genes)


def summarize_runs(runs: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate per-method summary metrics (mean ± std across seeds x targets) + paired tests."""
    by_method: Dict[str, List[Dict[str, object]]] = {}
    for r in runs:
        by_method.setdefault(str(r["method"]), []).append(r)

    summary: Dict[str, Dict[str, float]] = {}
    metrics = [
        "best_cos",
        "best_util",
        "mean_batch_util",
        "min_rel_err",
        "top10_recall",
        "top20_recall",
        "cum_regret",
        "heldout_r2",
        "heldout_pearson",
        "ci95_cov",
        "select_ms",
    ]
    for m, mruns in by_method.items():
        stats: Dict[str, float] = {"n_runs": float(len(mruns))}
        for k in metrics:
            vals = [float(r["final"].get(k, 0.0)) for r in mruns if r["final"]]
            stats[f"{k}_mean"] = float(np.mean(vals))
            stats[f"{k}_std"] = float(np.std(vals))
        summary[m] = stats

    # Round curves
    curves: Dict[str, List[Dict[str, float]]] = {}
    for m, mruns in by_method.items():
        n_r = len(mruns[0]["rounds"])
        c_list = []
        for ri in range(n_r):
            row: Dict[str, float] = {"round": float(ri + 1)}
            for k in ("best_cos", "best_util", "mean_batch_util", "min_rel_err", "top10_recall", "cum_regret", "heldout_pearson", "ci95_cov"):
                vals = [float(r["rounds"][ri].get(k, 0.0)) for r in mruns if len(r["rounds"]) > ri]
                row[f"{k}_mean"] = float(np.mean(vals))
                row[f"{k}_std"] = float(np.std(vals))
            if "lambda_t" in mruns[0]["rounds"][ri]:
                for k in ("lambda_t", "lambda_min_Vt", "tr_Vt_inv", "w_fro_norm", "alpha_w", "rho_w"):
                    vals = [float(r["rounds"][ri].get(k, 0.0)) for r in mruns if len(r["rounds"]) > ri]
                    row[f"{k}_mean"] = float(np.mean(vals))
            c_list.append(row)
        curves[m] = c_list

    # Paired Wilcoxon signed-rank tests (Dual-Causal vs baselines on best_cos, cum_regret, heldout_pearson)
    pvals_cos, pvals_reg, pvals_pear = [], [], []
    comp_methods = []
    if "Dual-Causal" in by_method:
        dc_map = {(r["target_idx"], r["seed"]): r["final"] for r in by_method["Dual-Causal"]}
        for m, mruns in by_method.items():
            if m in ("Dual-Causal", "Dual-Causal-Transfer"):
                continue
            b_map = {(r["target_idx"], r["seed"]): r["final"] for r in mruns}
            keys = sorted(set(dc_map.keys()) & set(b_map.keys()))
            if len(keys) < 5:
                continue
            dc_cos = [float(dc_map[k]["best_cos"]) for k in keys]
            b_cos = [float(b_map[k]["best_cos"]) for k in keys]
            dc_reg = [float(dc_map[k]["cum_regret"]) for k in keys]
            b_reg = [float(b_map[k]["cum_regret"]) for k in keys]
            dc_p = [float(dc_map[k]["heldout_pearson"]) for k in keys]
            b_p = [float(b_map[k]["heldout_pearson"]) for k in keys]
            comp_methods.append(m)
            for arr1, arr2, alt, bucket in (
                (dc_cos, b_cos, "greater", pvals_cos),
                (dc_reg, b_reg, "less", pvals_reg),
                (dc_p, b_p, "greater", pvals_pear),
            ):
                diff = np.array(arr1) - np.array(arr2)
                if np.allclose(diff, 0.0):
                    bucket.append(1.0)
                else:
                    _, pv = st.wilcoxon(arr1, arr2, alternative=alt, zero_method="wilcox")
                    bucket.append(float(pv))

    q_cos = benjamini_hochberg(pvals_cos)
    q_reg = benjamini_hochberg(pvals_reg)
    q_pear = benjamini_hochberg(pvals_pear)
    stats_tests = {
        m: {
            "p_best_cos": pvals_cos[i],
            "q_best_cos": q_cos[i],
            "p_cum_regret": pvals_reg[i],
            "q_cum_regret": q_reg[i],
            "p_pearson": pvals_pear[i],
            "q_pearson": q_pear[i],
        }
        for i, m in enumerate(comp_methods)
    }
    return {"summary": summary, "curves": curves, "wilcoxon_fdr": stats_tests}


def run_gpu_scaling_benchmark(cohort: CohortData, device: torch.device, batch_size: int = 32) -> List[Dict[str, float]]:
    """Measure clean exclusive per-round selection + update latency across pool sizes N on GPU."""
    sizes = [s for s in (500, 1000, 2000, 5000, len(cohort.pert_names)) if s <= len(cohort.pert_names)]
    if len(cohort.pert_names) not in sizes:
        sizes.append(len(cohort.pert_names))
    out: List[Dict[str, float]] = []
    methods = ["Dual-Causal", "DCD-FG", "GEARS-Active", "CPA-Active", "scGPT-Adapter-Active"]

    for N_sub in sizes:
        rng = np.random.default_rng(7)
        idx_sub = np.sort(rng.choice(len(cohort.pert_names), size=N_sub, replace=False))
        Phi_sub = cohort.Phi[idx_sub]
        Y_sub = cohort.Y[idx_sub]
        pir_sub = cohort.pert_in_readout[idx_sub] if cohort.pert_in_readout is not None else None
        y_star = cohort.targets[0]
        row: Dict[str, float] = {"N_pool": float(N_sub)}

        for m in methods:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            agent = build_agent(
                m, Phi_sub, y_star, seed=42, device=device,
                pert_in_readout=pir_sub, horizon=6, readout_genes=cohort.readout_genes,
            )
            # Warm-up 3 rounds, then measure median of rounds 4..6 (after cyclic W_t activates)
            dts: List[float] = []
            for r in range(6):
                t0 = time.perf_counter()
                b = agent.select_batch(batch_size)
                agent.observe(b, Y_sub[b])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if r >= 3:
                    dts.append(dt)
            row[f"{m}_ms"] = float(np.median(dts))
            if torch.cuda.is_available():
                row[f"{m}_vram_mb"] = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            else:
                row[f"{m}_vram_mb"] = 0.0
        out.append(row)
    return out


def _extract_signature_profile(
    cohort: CohortData,
    dc_runs_seed1: List[Dict[str, object]],
    rand_runs_seed1: List[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    """Extract real transcriptional response vectors across top Hallmark signature genes for Fig. 8."""
    if not dc_runs_seed1:
        return None
    best_dc = max(dc_runs_seed1, key=lambda r: float(r["final"]["best_cos"]))
    tidx = int(best_dc["target_idx"])
    y_star = cohort.targets[tidx]
    pos_idx = np.where(y_star > 1e-6)[0]
    neg_idx = np.where(y_star < -1e-6)[0]
    pos_sorted = pos_idx[np.argsort(-y_star[pos_idx])] if len(pos_idx) else np.array([], dtype=np.int64)
    neg_sorted = neg_idx[np.argsort(y_star[neg_idx])] if len(neg_idx) else np.array([], dtype=np.int64)
    if len(pos_sorted) >= 6 and len(neg_sorted) >= 6:
        g_idx = np.concatenate([pos_sorted[:6], neg_sorted[:6]])
    elif len(pos_sorted) > 0 and len(neg_sorted) > 0:
        g_idx = np.concatenate([pos_sorted[:6], neg_sorted[: (12 - min(6, len(pos_sorted)))]])
    else:
        g_idx = np.argsort(-np.abs(y_star))[: min(12, len(y_star))]
    # Sort descending by target sign/magnitude for clean red-to-blue heatmap ordering
    g_idx = g_idx[np.argsort(-y_star[g_idx])]

    oracle_idx = int(best_dc["oracle_idx"])
    top_d = best_dc["top_discovered"]
    dc1 = top_d[0]
    dc2 = top_d[1] if len(top_d) > 1 else top_d[0]

    rand_match = [r for r in rand_runs_seed1 if int(r["target_idx"]) == tidx]
    rand_top = rand_match[0]["top_discovered"][0] if rand_match else None

    out: Dict[str, object] = {
        "cohort": cohort.name,
        "target_name": str(best_dc["target_name"]),
        "genes": [cohort.readout_genes[int(i)] for i in g_idx],
        "target_vec": [float(x) for x in y_star[g_idx]],
        "oracle_pert": str(best_dc["oracle_pert"]),
        "oracle_cos": float(best_dc["final"]["oracle_cos"]),
        "oracle_vec": [float(x) for x in cohort.Y[oracle_idx, g_idx]],
        "dc_pert1": str(dc1["pert"]),
        "dc_cos1": float(dc1["cos"]),
        "dc_vec1": [float(x) for x in cohort.Y[int(dc1["pert_idx"]), g_idx]],
        "dc_pert2": str(dc2["pert"]),
        "dc_cos2": float(dc2["cos"]),
        "dc_vec2": [float(x) for x in cohort.Y[int(dc2["pert_idx"]), g_idx]],
    }
    if rand_top is not None:
        out["rand_pert"] = str(rand_top["pert"])
        out["rand_cos"] = float(rand_top["cos"])
        out["rand_vec"] = [float(x) for x in cohort.Y[int(rand_top["pert_idx"]), g_idx]]
    return out


def run_suite(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    shm_dir = Path(getattr(args, "shm_dir", "/dev/shm/p8_cohorts_cache"))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    stage = getattr(args, "stage", "all").strip()
    print(f"[Dual-Causal Suite] device={device} smoke={args.smoke} seeds={args.n_seeds} stage={stage}")

    import gc

    ALL_COHORT_NAMES = ["K562-Ess", "RPE1-Ess", "K562-GWPS", "Norman-Combo", "Jurkat-Ess", "HepG2-Ess"]
    cohorts: Dict[str, CohortData] = {}
    enrichr_libs = None

    if args.smoke:
        cohorts["Synth-Src"] = make_synthetic_cohort("Synth-Src", "K562", n_perts=240, d_readout=48, feature_dim=20, seed=1)
        cohorts["Synth-Tgt"] = make_synthetic_cohort("Synth-Tgt", "RPE1", n_perts=240, d_readout=48, feature_dim=20, seed=1, rewire_shift=0.35)
        n_rounds, batch_size, n_targets_max = 6, 8, 3
        cohort_names_all = ["Synth-Src", "Synth-Tgt"]
        for cname, c in cohorts.items():
            print(f"  Cohort {cname:14s}: cells={c.n_cells_total:,}, N_perts={len(c.pert_names):,}, d={len(c.readout_genes)}, M_targets={len(c.targets)}", flush=True)
    else:
        enrichr_libs = load_enrichr_libraries(data_dir)
        print(f"Loaded Enrichr libraries: { {k: len(v) for k, v in enrichr_libs.items()} }", flush=True)
        n_rounds, batch_size, n_targets_max = 12, 16, 8
        cohort_names_all = ALL_COHORT_NAMES

    def get_cohort(cname: str) -> CohortData:
        if cname in cohorts:
            return cohorts[cname]
        t_ld = time.perf_counter()
        shm_p = shm_dir / f"{cname}.pkl"
        if not args.smoke and shm_p.exists():
            with open(shm_p, "rb") as fh:
                c_obj = pickle.load(fh)
            cohorts[cname] = c_obj
            print(
                f"  [SHM] Cohort {cname:14s}: cells={c_obj.n_cells_total:,}, N_perts={len(c_obj.pert_names):,} ({time.perf_counter()-t_ld:.2f}s)",
                flush=True,
            )
            return c_obj
        print(f"  Loading {cname}...", flush=True)
        c_obj = _load_cohort_uncached(cname, data_dir, enrichr_libs)
        cohorts[cname] = c_obj
        print(
            f"  Cohort {cname:14s}: cells={c_obj.n_cells_total:,}, N_perts={len(c_obj.pert_names):,}, "
            f"d={len(c_obj.readout_genes)}, M_targets={len(c_obj.targets)} ({time.perf_counter()-t_ld:.1f}s)",
            flush=True,
        )
        return c_obj

    seeds = list(range(1, args.n_seeds + 1))
    all_methods = [
        "Random",
        "Pure-EIG",
        "Greedy-Exploit",
        "DCD-FG",
        "GEARS-Active",
        "CPA-Active",
        "scGPT-Adapter-Active",
        "Dual-Causal",
    ]
    abl_methods = [
        "Dual-Causal",
        "Abl-FixedLambda",
        "Abl-NoSubmodular",
        "Abl-DAGOnly",
        "Abl-NoCyclic",
        "Abl-NoEIG",
    ]

    src_name = "Synth-Src" if args.smoke else "K562-Ess"
    src_state_cache: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None]

    def get_src_state() -> Tuple[np.ndarray, np.ndarray]:
        if src_state_cache[0] is not None:
            return src_state_cache[0]
        shm_src = shm_dir / f"src_state_{src_name}.pkl"
        if not args.smoke and shm_src.exists():
            with open(shm_src, "rb") as fh:
                src_state_cache[0] = pickle.load(fh)
            return src_state_cache[0]
        src_state_cache[0] = fit_source_operator(get_cohort(src_name), device=device)
        return src_state_cache[0]

    stage = getattr(args, "stage", "all").strip()
    if stage == "scaling":
        scale_cohort = get_cohort("Synth-Src" if args.smoke else "K562-GWPS")
        scaling_results = run_gpu_scaling_benchmark(
            scale_cohort, device=device, batch_size=32 if not args.smoke else 8
        )
        _atomic_write_json(out_dir / "checkpoint_scaling.json", scaling_results, indent=2)
        master_path = out_dir / "dual_causal_master_results.json"
        if master_path.exists():
            with open(master_path, "r") as fh:
                master_old = json.load(fh)
            master_old["scaling"] = scaling_results
            _atomic_write_json(master_path, master_old, indent=2)
        print("SCALING_BENCHMARK_COMPLETE:", scaling_results[-1], flush=True)
        return

    if stage == "prep_shm":
        assert not args.smoke, "--stage prep_shm is only for non-smoke cohorts"
        shm_dir.mkdir(parents=True, exist_ok=True)
        t_prep = time.perf_counter()
        tasks = [
            (cname, str(data_dir), str(shm_dir), enrichr_libs)
            for cname in ALL_COHORT_NAMES
            if not (shm_dir / f"{cname}.pkl").exists()
        ]
        if tasks:
            for task_item in tasks:
                cname, n_cells, dt = _prep_shm_worker(task_item)
                print(f"  [PREP_SHM] {cname:14s}: {n_cells:,} cells cached in {dt:.1f}s", flush=True)
        shm_src = shm_dir / f"src_state_{src_name}.pkl"
        c_src = get_cohort(src_name)
        _atomic_write_pickle(shm_src, fit_source_operator(c_src, device=device))
        cohorts.pop(src_name, None)
        gc.collect()
        print(f"PREP_SHM_COMPLETE ({time.perf_counter()-t_prep:.1f}s)", flush=True)
        return

    def _cohort_dims(cname: str) -> Tuple[int, int, int]:
        if cname == "K562-GWPS":
            return n_targets_max, 32, n_rounds
        if cname == "Norman-Combo":
            return n_targets_max, 8, 8
        return n_targets_max, batch_size, n_rounds

    def _ckpt_is_valid(ckpt: Dict[str, object], expected_n_runs: int) -> bool:
        summ = ckpt.get("summary", {})
        dc = summ.get("Dual-Causal", {}) if isinstance(summ, dict) else {}
        return (
            int(dc.get("n_runs", -1)) == expected_n_runs
            and bool(ckpt.get("case_studies"))
            and ("signature_profile" in ckpt)
        )

    def _assemble_cohort_from_shards(cname: str) -> Optional[Dict[str, object]]:
        shard_files = sorted(out_dir.glob(f"shard_cohort_{cname}_*.json"))
        if not shard_files:
            return None
        M_exp, b_sz, r_cnt = _cohort_dims(cname)
        dedup: Dict[Tuple[str, int, int], Dict[str, object]] = {}
        for sp in shard_files:
            with open(sp, "r") as fh:
                sd = json.load(fh)
            if int(sd.get("n_seeds", -1)) != args.n_seeds:
                continue
            for r in sd.get("runs", []):
                dedup[(str(r["method"]), int(r["target_idx"]), int(r["seed"]))] = r
        dc_keys = {(int(t), int(s)) for (m, t, s) in dedup if m == "Dual-Causal"}
        expected_pairs = {(t, s) for t in range(M_exp) for s in seeds}
        if not expected_pairs.issubset(dc_keys):
            return None

        c = get_cohort(cname)
        M = min(len(c.targets), n_targets_max)
        runs = list(dedup.values())
        agg = summarize_runs(runs)
        meta = {
            "cell_line": c.cell_line,
            "n_cells_total": c.n_cells_total,
            "n_perts": len(c.pert_names),
            "d_readout": len(c.readout_genes),
            "r_dim": int(c.Phi.shape[1]),
            "n_targets": M,
            "batch_size": b_sz,
            "n_rounds": r_cnt,
            "extra": c.metadata,
        }
        cs_rows = [
            {
                "target": r["target_name"],
                "top_discovered": r["top_discovered"],
                "best_cos": r["final"]["best_cos"],
                "oracle_cos": r["final"]["oracle_cos"],
            }
            for r in sorted(
                (x for x in runs if x["method"] == "Dual-Causal" and int(x["seed"]) == 1),
                key=lambda x: int(x["target_idx"]),
            )
        ]
        sig_prof = _extract_signature_profile(
            c,
            [r for r in runs if r["method"] == "Dual-Causal" and int(r["seed"]) == 1],
            [r for r in runs if r["method"] == "Random" and int(r["seed"]) == 1],
        )
        ckpt_obj = {
            "metadata": meta,
            "case_studies": cs_rows,
            "signature_profile": sig_prof,
            **agg,
        }
        _atomic_write_json(out_dir / f"checkpoint_{cname}.json", ckpt_obj, indent=2)
        if not args.smoke and cname != src_name:
            cohorts.pop(cname, None)
            gc.collect()
        return ckpt_obj

    def _assemble_abl_from_shards(cname: str, M_exp: int) -> Optional[Dict[str, object]]:
        shard_files = sorted(out_dir.glob(f"shard_abl_{cname}_*.json"))
        if not shard_files:
            return None
        dedup: Dict[Tuple[str, int, int], Dict[str, object]] = {}
        for sp in shard_files:
            with open(sp, "r") as fh:
                sd = json.load(fh)
            if int(sd.get("n_seeds", -1)) != args.n_seeds:
                continue
            for r in sd.get("runs", []):
                dedup[(str(r["method"]), int(r["target_idx"]), int(r["seed"]))] = r
        expected = {(m, t, s) for m in abl_methods for t in range(M_exp) for s in seeds}
        if not expected.issubset(set(dedup.keys())):
            return None
        agg = summarize_runs(list(dedup.values()))
        _atomic_write_json(out_dir / f"checkpoint_abl_{cname}.json", agg, indent=2)
        return agg

    cohort_summaries: Dict[str, object] = {}
    case_studies: Dict[str, object] = {}
    signature_profiles: Dict[str, object] = {}
    cohort_metadata: Dict[str, object] = {}

    resume_mode = bool(getattr(args, "resume", False))
    target_cohorts: Optional[List[str]] = None
    target_slice: Optional[Tuple[int, int]] = None
    run_main = stage in ("all", "finalize") or stage.startswith("cohort:")
    if stage.startswith("cohort:"):
        cohort_spec = stage.split(":", 1)[1]
        if "@" in cohort_spec:
            cname_part, slice_part = cohort_spec.split("@", 1)
            s_idx, e_idx = slice_part.split(":", 1)
            target_cohorts = [cname_part.strip()]
            target_slice = (int(s_idx), int(e_idx))
        else:
            target_cohorts = [s.strip() for s in cohort_spec.split(",") if s.strip()]
    elif stage in ("all", "finalize"):
        target_cohorts = list(cohort_names_all)

    if run_main and target_cohorts is not None:
        for cname in target_cohorts:
            ckpt_path = out_dir / f"checkpoint_{cname}.json"
            M_exp, _, _ = _cohort_dims(cname)
            expected_runs = (3 if args.smoke else M_exp) * args.n_seeds

            if target_slice is None:
                ckpt = None
                if resume_mode and ckpt_path.exists():
                    with open(ckpt_path, "r") as fh:
                        cand = json.load(fh)
                    if _ckpt_is_valid(cand, expected_runs):
                        ckpt = cand
                if ckpt is None and resume_mode:
                    ckpt = _assemble_cohort_from_shards(cname)
                if ckpt is not None:
                    cohort_metadata[cname] = ckpt["metadata"]
                    cohort_summaries[cname] = {
                        k: ckpt[k] for k in ("summary", "curves", "wilcoxon_fdr") if k in ckpt
                    }
                    case_studies[cname] = ckpt["case_studies"]
                    if ckpt.get("signature_profile"):
                        signature_profiles[cname] = ckpt["signature_profile"]
                    dc_s = cohort_summaries[cname]["summary"]["Dual-Causal"]
                    print(
                        f"  [RESUME {cname}] loaded n_runs={int(dc_s['n_runs'])}: cos={dc_s['best_cos_mean']:.4f}, "
                        f"top10={dc_s['top10_recall_mean']:.3f}, regret={dc_s['cum_regret_mean']:.2f}",
                        flush=True,
                    )
                    continue

            c = get_cohort(cname)
            M = min(len(c.targets), n_targets_max)
            b_sz = 32 if cname == "K562-GWPS" else (8 if cname == "Norman-Combo" else batch_size)
            r_cnt = 8 if cname == "Norman-Combo" else n_rounds

            init_obs = None
            cand_mask = None
            if cname == "Norman-Combo":
                init_obs = np.where(~c.is_combo)[0]
                cand_mask = c.is_combo.copy()

            t_c0 = time.perf_counter()
            print(f"\n=== Running Main Benchmark on {cname} (slice={target_slice}, seeds={args.n_seeds}) ===", flush=True)
            methods_here = list(all_methods)
            need_transfer = cname in ("RPE1-Ess", "Jurkat-Ess", "HepG2-Ess", "Synth-Tgt")
            src_state_here = get_src_state() if need_transfer else None
            if need_transfer:
                methods_here.append("Dual-Causal-Transfer")

            methods_spec = str(getattr(args, "methods", "all")).strip()
            if methods_spec and methods_spec.lower() != "all":
                req_set = {x.strip() for x in methods_spec.split(",") if x.strip()}
                methods_here = [m for m in methods_here if m in req_set]
            update_shards = bool(getattr(args, "update_shards", False))

            if target_slice is not None:
                s_idx, e_idx = target_slice[0], min(M, target_slice[1])
                shard_path = out_dir / f"shard_cohort_{cname}_{s_idx}_{e_idx}.json"
                runs: List[Dict[str, object]] = []
                done_targets: set[int] = set()
                if update_shards and shard_path.exists():
                    with open(shard_path, "r") as fh:
                        sd = json.load(fh)
                    if int(sd.get("n_seeds", -1)) == args.n_seeds:
                        replace_set = set(methods_here)
                        runs = [r for r in sd.get("runs", []) if str(r.get("method")) not in replace_set]
                        ckpt_p = out_dir / f"checkpoint_{cname}.json"
                        if ckpt_p.exists():
                            ckpt_p.unlink()
                elif resume_mode and shard_path.exists():
                    with open(shard_path, "r") as fh:
                        sd = json.load(fh)
                    if int(sd.get("n_seeds", -1)) == args.n_seeds:
                        runs = sd.get("runs", [])
                        done_targets = {
                            t for t in range(s_idx, e_idx)
                            if sum(1 for r in runs if r["method"] == "Dual-Causal" and int(r["target_idx"]) == t) >= len(seeds)
                        }
                for tidx in range(s_idx, e_idx):
                    if tidx in done_targets:
                        continue
                    for seed in seeds:
                        for m in methods_here:
                            s_state = src_state_here if m == "Dual-Causal-Transfer" else None
                            runs.append(
                                evaluate_closed_loop_run(
                                    c, tidx, m, seed, r_cnt, b_sz, device,
                                    initial_obs_indices=init_obs,
                                    candidate_mask=cand_mask,
                                    source_state=s_state,
                                )
                            )
                    done_targets.add(tidx)
                    _atomic_write_json(
                        shard_path,
                        {"cohort": cname, "n_seeds": args.n_seeds, "slice": [s_idx, e_idx], "runs": runs},
                    )
                    print(f"    [{cname}@{s_idx}:{e_idx}] target {tidx + 1}/{M} ({time.perf_counter()-t_c0:.1f}s)", flush=True)
                continue

            runs = []
            part_path = out_dir / f"partial_{cname}.json"
            done_targets = set()
            if resume_mode and part_path.exists():
                with open(part_path, "r") as fh:
                    part_raw = json.load(fh)
                if isinstance(part_raw, list) and all(
                    sum(1 for r in part_raw if r["method"] == "Dual-Causal" and int(r["target_idx"]) == t) in (0, len(seeds))
                    for t in range(M)
                ):
                    runs = part_raw
                    done_targets = {int(r["target_idx"]) for r in runs}
                    print(f"    [{cname}] resumed {len(done_targets)}/{M} targets.", flush=True)

            for tidx in range(M):
                if tidx in done_targets:
                    continue
                for seed in seeds:
                    for m in methods_here:
                        s_state = src_state_here if m == "Dual-Causal-Transfer" else None
                        runs.append(
                            evaluate_closed_loop_run(
                                c, tidx, m, seed, r_cnt, b_sz, device,
                                initial_obs_indices=init_obs,
                                candidate_mask=cand_mask,
                                source_state=s_state,
                            )
                        )
                done_targets.add(tidx)
                _atomic_write_json(part_path, runs)
                print(
                    f"    [{cname}] target {tidx + 1}/{M} ({c.target_names[tidx]}) finished ({time.perf_counter()-t_c0:.1f}s)",
                    flush=True,
                )

            agg = summarize_runs(runs)
            cohort_summaries[cname] = agg
            cohort_metadata[cname] = {
                "cell_line": c.cell_line,
                "n_cells_total": c.n_cells_total,
                "n_perts": len(c.pert_names),
                "d_readout": len(c.readout_genes),
                "r_dim": int(c.Phi.shape[1]),
                "n_targets": M,
                "batch_size": b_sz,
                "n_rounds": r_cnt,
                "extra": c.metadata,
            }
            case_studies[cname] = [
                {
                    "target": r["target_name"],
                    "top_discovered": r["top_discovered"],
                    "best_cos": r["final"]["best_cos"],
                    "oracle_cos": r["final"]["oracle_cos"],
                }
                for r in runs
                if r["method"] == "Dual-Causal" and int(r["seed"]) == 1
            ]
            sig_prof = _extract_signature_profile(
                c,
                [r for r in runs if r["method"] == "Dual-Causal" and int(r["seed"]) == 1],
                [r for r in runs if r["method"] == "Random" and int(r["seed"]) == 1],
            )
            if sig_prof is not None:
                signature_profiles[cname] = sig_prof

            dc_s = agg["summary"]["Dual-Causal"]
            print(
                f"  [{cname}] ({time.perf_counter()-t_c0:.1f}s) Dual-Causal: "
                f"cos={dc_s['best_cos_mean']:.4f}, top10={dc_s['top10_recall_mean']:.3f}, "
                f"regret={dc_s['cum_regret_mean']:.2f}, R_pear={dc_s['heldout_pearson_mean']:.3f}, "
                f"CI95={dc_s['ci95_cov_mean']:.3f}",
                flush=True,
            )

            _atomic_write_json(
                ckpt_path,
                {
                    "metadata": cohort_metadata[cname],
                    "case_studies": case_studies[cname],
                    "signature_profile": sig_prof,
                    **agg,
                },
                indent=2,
            )
            if not args.smoke and cname != src_name:
                cohorts.pop(cname, None)
                gc.collect()

    if stage.startswith("cohort:"):
        print(f"Stage {stage} completed.", flush=True)
        return

    # Suite 2: Component Ablation Study (supports @start:end sharding)
    default_abl = ["Synth-Tgt"] if args.smoke else ["K562-GWPS", "RPE1-Ess", "Jurkat-Ess"]
    abl_slice: Optional[Tuple[int, int]] = None
    if stage.startswith("abl:"):
        abl_spec = stage.split(":", 1)[1]
        if "@" in abl_spec:
            ac_part, as_part = abl_spec.split("@", 1)
            sa, ea = as_part.split(":", 1)
            abl_cohorts = [ac_part.strip()]
            abl_slice = (int(sa), int(ea))
        else:
            abl_cohorts = [s.strip() for s in abl_spec.split(",") if s.strip()]
    else:
        abl_cohorts = default_abl

    ablation_results: Dict[str, object] = {}
    if stage in ("all", "finalize", "ablations") or stage.startswith("abl:"):
        for cname in abl_cohorts:
            abl_ckpt = out_dir / f"checkpoint_abl_{cname}.json"
            M_exp = 3 if args.smoke else n_targets_max
            if abl_slice is None:
                loaded_abl = None
                if resume_mode and abl_ckpt.exists():
                    with open(abl_ckpt, "r") as fh:
                        cand = json.load(fh)
                    dc_n = int(cand.get("summary", {}).get("Dual-Causal", {}).get("n_runs", -1))
                    if dc_n == M_exp * args.n_seeds:
                        loaded_abl = cand
                if loaded_abl is None and resume_mode:
                    loaded_abl = _assemble_abl_from_shards(cname, M_exp)
                if loaded_abl is not None:
                    ablation_results[cname] = loaded_abl
                    print(f"  [RESUME Ablation {cname}] loaded n_runs={M_exp * args.n_seeds}.", flush=True)
                    continue

            c = get_cohort(cname)
            M = min(len(c.targets), n_targets_max)
            b_sz = 32 if cname == "K562-GWPS" else batch_size
            t_a0 = time.perf_counter()

            if abl_slice is not None:
                sa, ea = abl_slice[0], min(M, abl_slice[1])
                ashard_p = out_dir / f"shard_abl_{cname}_{sa}_{ea}.json"
                runs_abl: List[Dict[str, object]] = []
                done_t: set[int] = set()
                if resume_mode and ashard_p.exists():
                    with open(ashard_p, "r") as fh:
                        sd = json.load(fh)
                    if int(sd.get("n_seeds", -1)) == args.n_seeds:
                        runs_abl = sd.get("runs", [])
                        done_t = {
                            t for t in range(sa, ea)
                            if sum(1 for r in runs_abl if r["method"] == "Dual-Causal" and int(r["target_idx"]) == t) >= len(seeds)
                        }
                for tidx in range(sa, ea):
                    if tidx in done_t:
                        continue
                    for seed in seeds:
                        for m in abl_methods:
                            runs_abl.append(evaluate_closed_loop_run(c, tidx, m, seed, n_rounds, b_sz, device))
                    done_t.add(tidx)
                    _atomic_write_json(
                        ashard_p,
                        {"cohort": cname, "n_seeds": args.n_seeds, "slice": [sa, ea], "runs": runs_abl},
                    )
                    print(f"    [Ablation {cname}@{sa}:{ea}] target {tidx + 1}/{M} ({time.perf_counter()-t_a0:.1f}s)", flush=True)
                continue

            runs_abl = []
            for tidx in range(M):
                for seed in seeds:
                    for m in abl_methods:
                        runs_abl.append(evaluate_closed_loop_run(c, tidx, m, seed, n_rounds, b_sz, device))
                print(f"    [Ablation {cname}] target {tidx + 1}/{M} ({time.perf_counter()-t_a0:.1f}s)", flush=True)
            ablation_results[cname] = summarize_runs(runs_abl)
            _atomic_write_json(abl_ckpt, ablation_results[cname], indent=2)
            print(f"  [Ablation {cname}] done ({time.perf_counter()-t_a0:.1f}s).", flush=True)
            if not args.smoke and cname not in (src_name, "K562-GWPS"):
                cohorts.pop(cname, None)
                gc.collect()

    if stage == "ablations" or stage.startswith("abl:"):
        print(f"Stage {stage} completed.", flush=True)
        return

    # Suite 2B: Sensitivity Grid (lambda_0 sweep & Iso-Budget (T, B) frontier)
    grid_ckpt = out_dir / "checkpoint_sensitivity_grid.json"
    sensitivity_grid: Dict[str, object] = {}
    if stage == "grid" or (not args.smoke and stage == "all"):
        grid_loaded = None
        if resume_mode and grid_ckpt.exists():
            with open(grid_ckpt, "r") as fh:
                cand_g = json.load(fh)
            if int(cand_g.get("n_seeds", -1)) == args.n_seeds and cand_g.get("lambda_sweep"):
                grid_loaded = cand_g
        if grid_loaded is not None:
            sensitivity_grid = grid_loaded
            print(f"  [RESUME Grid] loaded checkpoint (n_seeds={args.n_seeds}).", flush=True)
        else:
            t_g0 = time.perf_counter()
            print("\n=== Running 10-Seed Sensitivity Grid (lambda_0 & Iso-Budget T x B) ===", flush=True)
            lam_rows: List[Dict[str, object]] = []
            iso_rows: List[Dict[str, object]] = []
            grid_specs = (
                [("Synth-Tgt", 16, [(6, 8), (3, 16)])]
                if args.smoke
                else [
                    ("K562-GWPS", 32, [(48, 8), (24, 16), (12, 32), (6, 64)]),
                    ("RPE1-Ess", 16, [(24, 8), (12, 16), (6, 32), (3, 64)]),
                ]
            )

            def _agg_grid_runs(g_runs: List[Dict[str, object]]) -> Dict[str, float]:
                out_stats: Dict[str, float] = {"n_runs": float(len(g_runs))}
                for mk in ("best_cos", "top10_recall", "cum_regret", "heldout_pearson"):
                    vals = [float(r["final"][mk]) for r in g_runs]
                    out_stats[f"{mk}_mean"] = float(np.mean(vals))
                    out_stats[f"{mk}_std"] = float(np.std(vals))
                return out_stats

            for cname, def_b, iso_pairs in grid_specs:
                c = get_cohort(cname)
                M = min(len(c.targets), n_targets_max)
                def_r = 6 if args.smoke else n_rounds
                def_lam = DualCausalConfig().lambda_0
                lam_grid = tuple(sorted({0.0, 0.12, 0.28, def_lam, 0.68, 0.90}))
                for lam in lam_grid:
                    cfg_g = DualCausalConfig(lambda_0=lam)
                    g_runs = [
                        evaluate_closed_loop_run(c, tidx, "Dual-Causal", seed, def_r, def_b, device, agent_cfg_override=cfg_g)
                        for tidx in range(M) for seed in seeds
                    ]
                    lam_rows.append({"cohort": cname, "lambda_0": lam, "n_rounds": def_r, "batch_size": def_b, "budget": def_r * def_b, **_agg_grid_runs(g_runs)})
                for n_r, b_sz in iso_pairs:
                    g_runs = [
                        evaluate_closed_loop_run(c, tidx, "Dual-Causal", seed, n_r, b_sz, device)
                        for tidx in range(M) for seed in seeds
                    ]
                    iso_rows.append({"cohort": cname, "lambda_0": def_lam, "n_rounds": n_r, "batch_size": b_sz, "budget": n_r * b_sz, **_agg_grid_runs(g_runs)})
                print(f"    [Grid {cname}] completed ({time.perf_counter()-t_g0:.1f}s)", flush=True)
                if not args.smoke and cname not in (src_name, "K562-GWPS"):
                    cohorts.pop(cname, None)
                    gc.collect()
            sensitivity_grid = {"n_seeds": args.n_seeds, "lambda_sweep": lam_rows, "isobudget_sweep": iso_rows}
            _atomic_write_json(grid_ckpt, sensitivity_grid, indent=2)
            print(f"  [Grid] saved checkpoint ({time.perf_counter()-t_g0:.1f}s).", flush=True)
        if stage == "grid":
            return
    elif grid_ckpt.exists():
        with open(grid_ckpt, "r") as fh:
            cand_g = json.load(fh)
        if int(cand_g.get("n_seeds", -1)) == args.n_seeds:
            sensitivity_grid = cand_g

    # Suite 3: Cross-Cell-Line Rewiring Distance Diagnostics (Theorem 4, gene-symbol aligned & scale-normalized)
    transfer_diag: List[Dict[str, float | str]] = []
    if not args.smoke:
        Theta_src, _, src_genes = get_src_state()
        src_map = {str(g).upper(): i for i, g in enumerate(src_genes)}
        for tgt_name in ("RPE1-Ess", "Jurkat-Ess", "HepG2-Ess"):
            c_tgt = get_cohort(tgt_name)
            Theta_tgt, _, tgt_genes = fit_source_operator(c_tgt, device=device)
            shared_pairs = [
                (src_map[str(g).upper()], j)
                for j, g in enumerate(tgt_genes)
                if str(g).upper() in src_map
            ]
            s_idx = [p[0] for p in shared_pairs]
            t_idx = [p[1] for p in shared_pairs]
            Ts = Theta_src[s_idx]
            Tt = Theta_tgt[t_idx]
            Ts_u = Ts / (np.linalg.norm(Ts) + 1e-8)
            Tt_u = Tt / (np.linalg.norm(Tt) + 1e-8)
            rewire_rel = float(np.linalg.norm(Tt_u - Ts_u))
            shared_cos = float(np.sum(Tt_u * Ts_u))
            dc_s = cohort_summaries[tgt_name]["summary"]["Dual-Causal"]
            tr_s = cohort_summaries[tgt_name]["summary"]["Dual-Causal-Transfer"]
            transfer_diag.append({
                "source": src_name,
                "target": tgt_name,
                "n_shared_genes": int(len(shared_pairs)),
                "rewire_rel_l2": rewire_rel,
                "shared_cos": shared_cos,
                "scratch_regret": float(dc_s["cum_regret_mean"]),
                "transfer_regret": float(tr_s["cum_regret_mean"]),
                "scratch_cos": float(dc_s["best_cos_mean"]),
                "transfer_cos": float(tr_s["best_cos_mean"]),
                "round1_scratch_cos": float(cohort_summaries[tgt_name]["curves"]["Dual-Causal"][0]["best_cos_mean"]),
                "round1_transfer_cos": float(cohort_summaries[tgt_name]["curves"]["Dual-Causal-Transfer"][0]["best_cos_mean"]),
            })
            cohorts.pop(tgt_name, None)
            gc.collect()

    # Suite 4: GPU Scalability Benchmark (reuses checkpoint_scaling.json in resume mode if present)
    scale_ckpt = out_dir / "checkpoint_scaling.json"
    if resume_mode and scale_ckpt.exists():
        with open(scale_ckpt, "r") as fh:
            scaling_results = json.load(fh)
        print("  [RESUME Scaling] loaded checkpoint_scaling.json.", flush=True)
    else:
        scale_cohort = get_cohort("Synth-Src" if args.smoke else "K562-GWPS")
        scaling_results = run_gpu_scaling_benchmark(scale_cohort, device=device, batch_size=32 if not args.smoke else 8)
        _atomic_write_json(scale_ckpt, scaling_results, indent=2)

    total_cells_all = int(sum(int(m["n_cells_total"]) for m in cohort_metadata.values()))
    master = {
        "environment": {
            "device": str(device),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "smoke_mode": bool(args.smoke),
            "n_seeds": args.n_seeds,
            "total_cells_across_cohorts": total_cells_all,
        },
        "cohorts": cohort_metadata,
        "main_benchmark": cohort_summaries,
        "ablations": ablation_results,
        "transfer_diagnostics": transfer_diag,
        "scaling": scaling_results,
        "sensitivity_grid": sensitivity_grid,
        "case_studies": case_studies,
        "signature_profiles": signature_profiles,
    }
    master_path = out_dir / "dual_causal_master_results.json"
    _atomic_write_json(master_path, master, indent=2)
    print(f"\nSaved complete experiment artifact -> {master_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/content/dual_causal_data")
    parser.add_argument("--out-dir", type=str, default="/content/dual_causal_results")
    parser.add_argument("--shm-dir", type=str, default="/dev/shm/p8_cohorts_cache")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage", type=str, default="all")
    parser.add_argument("--methods", type=str, default="all")
    parser.add_argument("--update-shards", action="store_true")
    run_suite(parser.parse_args())
