"""Dual-Causal: Closed-Loop Bayesian Cyclic SCM + Submodular EIG Dual Control (Paper 8).

Implements:
  - Deterministic two-scale QR-orthogonalized centered RFF pathway lifting psi(phi)
  - Online monotone LOO-GCV Empirical-Bayes prior precision adaptation
  - Low-rank Cyclic Structural Causal Model: W_t = P_k M_t P_k^T, ||M_t||_2 <= rho_max < 1
  - Localized direct-instrument 4-fold cross-fitted 2SLS estimation of M_t (cyclic / dag / none)
  - Bounded scale-invariant directional steering utility J(y; y*) = <y, e*> / sqrt(||y||^2 + c0^2)
  - Exact monotone submodular Dual-Control batch selection via rank-1 Woodbury updates
  - Adaptive exploration-exploitation schedule lambda_t decaying monotonically with information gain
  - Cross-cell-line empirical-Bayes causal transfer with sample-size decay kappa_t (Dual-Causal-Transfer)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


STEERING_DAMP_C0 = 0.5


def directional_steering_utility(
    Y: torch.Tensor,
    target_unit: torch.Tensor,
    c0: float = STEERING_DAMP_C0,
) -> torch.Tensor:
    """Scale-invariant bounded steering utility J(y; y*) in (-1, 1), Lipschitz L_J <= 2/c0."""
    proj = Y @ target_unit
    denom = torch.sqrt(torch.sum(Y * Y, dim=1) + (c0 * c0))
    return proj / denom


def directional_steering_utility_np(
    Y: np.ndarray,
    target_y: np.ndarray,
    c0: float = STEERING_DAMP_C0,
) -> np.ndarray:
    """NumPy version of J(y; y*) matching PyTorch identically."""
    e_star = target_y / (float(np.linalg.norm(target_y)) + 1e-8)
    proj = Y @ e_star
    denom = np.sqrt(np.sum(Y * Y, axis=1) + (c0 * c0))
    return (proj / denom).astype(np.float32)


@dataclass
class DualCausalConfig:
    prior_prec: float = 0.80           # Initial V_0 linear pathway block precision
    rff_prior_prec: float = 3.00       # Initial V_0 nonlinear RFF block precision
    obs_noise_var: float = 0.08        # sigma^2 in conjugate precision update
    eig_noise_var: float = 0.025       # sigma_eig^2 in logdet EIG kernel
    lambda_0: float = 0.48             # initial dual-control exploration weight
    horizon: int = 12                  # finite screening horizon T
    beta_0: float = 0.028              # UCB epistemic bonus scale
    rff_dim: int = 24                  # two-scale QR-orthogonalized centered RFF dimension (0 disables)
    rff_gamma_low: float = 0.80        # coarse RFF bandwidth scale
    rff_gamma_high: float = 1.55       # fine RFF bandwidth scale
    adaptive_prior: bool = True        # monotone LOO-GCV empirical-Bayes precision adaptation
    structural_mode: str = "cyclic"    # "cyclic" | "dag" | "none"
    rho_max: float = 0.72              # spectral contraction cap ||M_t||_2 <= rho_max < 1
    w_ridge: float = 6.0               # ridge regularization on low-rank module coupling M_t
    max_modules: int = 12              # rank k of cyclic structural module subspace P_k
    adaptive_lambda: bool = True       # adaptive lambda_t schedule (Theorem 3)
    use_submodular: bool = True        # rank-1 Woodbury submodular diversity (Theorem 2)
    use_eig: bool = True               # False -> Greedy + UCB ablation
    transfer_tau: float = 0.85         # initial cross-cell-line precision shrinkage
    eb_mode: str = "elementwise"       # "elementwise" (v3 non-canceling) | "row" (legacy)
    eb_shrink: float = 0.12            # legacy row EB shrinkage strength
    eb_lin: float = 0.18               # elementwise EB t-shrinkage on linear coordinates
    eb_rff: float = 0.55               # stronger elementwise EB t-shrinkage on RFF coordinates
    eb_min_weight: float = 0.55        # floor on elementwise shrinkage factor
    use_cis_anchor: bool = True        # propagate cis-knockdown anchor via cyclic resolvent
    c0_adaptive: bool = True           # align damping c_0 to posterior prediction scale
    round1_prior_jitter: float = 0.025 # seed-diverse prior draw at round 0 before observations
    c0: float = STEERING_DAMP_C0       # universal steering damping constant


def _orthogonal_gaussian_block(
    r_in: int, n_cols: int, gamma: float, gen: torch.Generator
) -> torch.Tensor:
    """Construct orthogonal random projection matrix in R^{r_in x n_cols} (Yu et al., 2016)."""
    blocks = []
    cols_left = n_cols
    while cols_left > 0:
        c = min(r_in, cols_left)
        G = torch.randn((r_in, r_in), generator=gen, dtype=torch.float32)
        Q, _ = torch.linalg.qr(G)
        norms = torch.linalg.norm(torch.randn((r_in, c), generator=gen, dtype=torch.float32), dim=0)
        blocks.append(Q[:, :c] * (norms[None, :] * gamma))
        cols_left -= c
    return torch.cat(blocks, dim=1)


def _lift_centered_rff(
    Phi_base: torch.Tensor,
    rff_dim: int,
    gamma_low: float,
    gamma_high: float,
) -> torch.Tensor:
    """Deterministic zero-leakage two-scale orthogonal centered RFF lifting psi(phi) with psi(0)=0."""
    if rff_dim <= 0:
        return Phi_base
    r_in = Phi_base.shape[1]
    d1 = rff_dim // 2
    d2 = rff_dim - d1
    gen = torch.Generator(device="cpu").manual_seed(2026)

    omegas = []
    if d1 > 0:
        omegas.append(_orthogonal_gaussian_block(r_in, d1, gamma_low, gen))
    if d2 > 0:
        omegas.append(_orthogonal_gaussian_block(r_in, d2, gamma_high, gen))
    omega = torch.cat(omegas, dim=1).to(Phi_base.device)
    bias = (torch.rand((1, rff_dim), generator=gen, dtype=torch.float32) * (2.0 * np.pi)).to(
        Phi_base.device
    )

    proj = Phi_base @ omega + bias
    scale = 0.55 / float(np.sqrt(rff_dim))
    rff_feat = scale * (torch.cos(proj) - torch.cos(bias))
    return torch.cat([Phi_base, rff_feat], dim=1)


class DualCausalAgent:
    """GPU-accelerated closed-loop Dual-Causal discovery and optimal intervention agent."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        cfg: Optional[DualCausalConfig] = None,
        device: Optional[torch.device] = None,
        source_state: Optional[Tuple[Any, ...]] = None,
        seed: int = 42,
        pert_in_readout: Optional[np.ndarray] = None,
        readout_genes: Optional[List[str]] = None,
    ) -> None:
        self.cfg = cfg or DualCausalConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(seed)

        Phi_base = torch.as_tensor(Phi, dtype=torch.float32, device=self.device)
        self.r_base = Phi_base.shape[1]
        self.Phi = _lift_centered_rff(
            Phi_base, self.cfg.rff_dim, self.cfg.rff_gamma_low, self.cfg.rff_gamma_high
        )
        self.N, self.r = self.Phi.shape
        self.target_y = torch.as_tensor(target_y, dtype=torch.float32, device=self.device)
        self.d = int(self.target_y.shape[0])
        t_norm = float(torch.linalg.norm(self.target_y).item()) + 1e-8
        self.target_unit = self.target_y / t_norm
        self.pert_in_readout: Optional[torch.Tensor] = (
            torch.as_tensor(pert_in_readout, dtype=torch.long, device=self.device)
            if pert_in_readout is not None
            else None
        )
        self.med_y_norm = max(0.5, float(torch.linalg.norm(self.target_y).item()))

        self.V_0 = self._make_prior_matrix(self.cfg.prior_prec, self.cfg.rff_prior_prec)
        self.B_0 = torch.zeros((self.d, self.r), dtype=torch.float32, device=self.device)
        self.Theta_src: Optional[torch.Tensor] = None
        self.V_src: Optional[torch.Tensor] = None

        if source_state is not None:
            theta_src_np = np.asarray(source_state[0], dtype=np.float32)
            v_src_np = np.asarray(source_state[1], dtype=np.float32)
            src_genes = source_state[2] if len(source_state) >= 3 else None
            if src_genes is not None and readout_genes is not None and theta_src_np.shape[1] == self.r:
                src_map = {str(g).upper(): idx for idx, g in enumerate(src_genes)}
                theta_aligned = np.zeros((self.d, self.r), dtype=np.float32)
                for j, g in enumerate(readout_genes):
                    s_idx = src_map.get(str(g).upper())
                    if s_idx is not None:
                        theta_aligned[j] = theta_src_np[s_idx]
            else:
                theta_aligned = theta_src_np
            Theta_src_raw = torch.as_tensor(theta_aligned, dtype=torch.float32, device=self.device)
            pred0_med = float(torch.median(torch.linalg.norm(self.Phi @ Theta_src_raw.T, dim=1)).item())
            if pred0_med > 1e-6:
                self.Theta_src = Theta_src_raw * (self.med_y_norm / pred0_med)
            else:
                self.Theta_src = Theta_src_raw
            self.V_src = torch.as_tensor(v_src_np, dtype=torch.float32, device=self.device)
            tr_src = float(torch.trace(self.V_src).item()) + 1e-8
            scale_src = (self.r * self.cfg.prior_prec) / tr_src
            self.V_src_norm = self.V_src * scale_src
            kappa_0 = self.cfg.transfer_tau
            self.V_prior_eff = self.V_0 + kappa_0 * self.V_src_norm
            self.B_prior_eff = (self.Theta_src @ (kappa_0 * self.V_src_norm)) @ torch.linalg.inv(
                self.V_prior_eff.cpu()
            ).to(self.device)
        else:
            self.V_src_norm = None
            self.V_prior_eff = self.V_0.clone()
            self.B_prior_eff = self.B_0.clone()

        self.V_t = self.V_prior_eff.clone()
        self.V_t_inv = torch.linalg.inv(self.V_t.cpu()).to(self.device)
        self.tr_V0_inv = float(torch.trace(torch.linalg.inv(self.V_0.cpu())).item())
        self.prev_tr_Vt_inv = float(torch.trace(self.V_t_inv).item())

        self.W_t = torch.zeros((self.d, self.d), dtype=torch.float32, device=self.device)
        self.I_minus_W_inv = torch.eye(self.d, dtype=torch.float32, device=self.device)
        self._last_Pk: Optional[torch.Tensor] = None
        self._last_Meff: Optional[torch.Tensor] = None
        self.B_t = self.B_prior_eff.clone()
        self.Theta_t = self.B_prior_eff.clone()
        self.amp_scale = 1.0
        self.cis_gamma = 0.0

        self.obs_indices: list[int] = []
        self.obs_idx_t: Optional[torch.Tensor] = None
        self.obs_Y: Optional[torch.Tensor] = None
        self.obs_Phi: Optional[torch.Tensor] = None
        self.obs_mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.round_idx = 0
        self.sigma_hat = float(np.sqrt(self.cfg.obs_noise_var))
        self.sigma_proj_hat = float(np.sqrt(self.cfg.obs_noise_var))
        self.coord_var_hat = torch.full((self.d,), self.cfg.obs_noise_var, dtype=torch.float32, device=self.device)
        self.alpha_w = 0.0
        self.rho_w = 0.0
        self.last_lambda_t = self.cfg.lambda_0
        self.active_p_lin = self.cfg.prior_prec
        self.active_p_rff = self.cfg.rff_prior_prec

    def _make_prior_matrix(self, p_lin: float, p_rff: float) -> torch.Tensor:
        diag_p = torch.full((self.r,), p_lin, dtype=torch.float32, device=self.device)
        if self.cfg.rff_dim > 0 and self.r > self.r_base:
            diag_p[self.r_base :] = p_rff
        return torch.diag(diag_p)

    def _spectral_design_factors(
        self, Phi_obs: torch.Tensor, V_prior: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute generalized eigendecomposition S_r via CPU LAPACK (zero cuSOLVER overhead)."""
        inv_var = 1.0 / self.cfg.obs_noise_var
        gram = inv_var * (Phi_obs.T @ Phi_obs) + 1e-5 * torch.eye(
            self.r, dtype=torch.float32, device=self.device
        )
        gram_c = gram.cpu()
        V_c = V_prior.cpu()
        nu, E_v = torch.linalg.eigh(0.5 * (V_c + V_c.T))
        nu = torch.clamp(nu, min=1e-7)
        V_inv_sqrt = (E_v * torch.rsqrt(nu)[None, :]) @ E_v.T
        H = V_inv_sqrt @ gram_c @ V_inv_sqrt
        delta, U_r = torch.linalg.eigh(0.5 * (H + H.T))
        delta = torch.clamp(delta, min=0.0)
        S_r = V_inv_sqrt @ U_r
        V_inv = (S_r * (1.0 / (delta + 1.0))[None, :]) @ S_r.T
        return gram, S_r.to(self.device), delta.to(self.device), V_inv.to(self.device)

    def _solve_sylvester_precomp(
        self,
        xy: torch.Tensor,
        B_prior_V: Optional[torch.Tensor],
        S_r: torch.Tensor,
        delta: torch.Tensor,
        Theta_0: torch.Tensor,
        P_k: Optional[torch.Tensor],
        M_eff: Optional[torch.Tensor],
        mu: torch.Tensor,
        Q_k: torch.Tensor,
        ImM: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form Kronecker-Sylvester cyclic MAP using precomputed k x k factors."""
        if P_k is None or M_eff is None:
            return Theta_0, Theta_0
        Pk_T = P_k.T
        rhs_k = Pk_T @ xy
        if B_prior_V is not None:
            rhs_k = rhs_k + (ImM.T @ (Pk_T @ B_prior_V))
        Z_k = (Q_k.T @ rhs_k @ S_r) / (mu[:, None] + delta[None, :])
        Theta_k = (Q_k @ Z_k) @ S_r.T
        Theta_raw = Theta_0 + P_k @ (Theta_k - (Pk_T @ Theta_0))
        B_raw = Theta_raw - P_k @ (M_eff @ Theta_k)
        return Theta_raw, B_raw

    def _solve_sylvester_from_factors(
        self,
        xy: torch.Tensor,
        B_prior_V: Optional[torch.Tensor],
        S_r: torch.Tensor,
        delta: torch.Tensor,
        Theta_0: torch.Tensor,
        P_k: Optional[torch.Tensor] = None,
        M_eff: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form Kronecker-Sylvester cyclic MAP (Theta_raw, B_raw) on rank-k module subspace."""
        if P_k is None or M_eff is None:
            return Theta_0, Theta_0
        k = int(M_eff.shape[0])
        I_k = torch.eye(k, dtype=torch.float32, device=self.device)
        ImM = I_k - M_eff
        K_M_c = (ImM.T @ ImM).cpu()
        mu, Q_k = torch.linalg.eigh(0.5 * (K_M_c + K_M_c.T))
        mu = torch.clamp(mu, min=1e-7).to(self.device)
        Q_k = Q_k.to(self.device)
        return self._solve_sylvester_precomp(
            xy, B_prior_V, S_r, delta, Theta_0, P_k, M_eff, mu, Q_k, ImM
        )

    def _shrink_direct_B(
        self,
        B_raw: torch.Tensor,
        V_inv: torch.Tensor,
        Y_rhs: torch.Tensor,
        Phi_obs: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Empirical-Bayes shrinkage in direct causal coordinates (breaks (I-W)^{-1}(I-W) cancellation)."""
        n_obs = Phi_obs.shape[0]
        if n_obs < 16:
            return B_raw
        if self.cfg.eb_mode == "row":
            if self.cfg.eb_shrink <= 0.0:
                return B_raw
            res_dir = Y_rhs - Phi_obs @ B_raw.T
            dof_d = max(1.0, float(n_obs) - 0.5 * float(min(n_obs - 1, self.r)))
            dir_var_g = torch.clamp(torch.sum(res_dir * res_dir, dim=0) / dof_d, min=0.01)
            b_row_sq = torch.sum(B_raw * B_raw, dim=1)
            tr_v_inv = torch.trace(V_inv) / float(self.r)
            w_eb = torch.clamp(
                1.0 - (self.cfg.eb_shrink * dir_var_g * tr_v_inv) / (b_row_sq + 1e-8),
                min=0.75,
                max=1.0,
            )
            return B_raw * w_eb[:, None]

        res_dir = Y_rhs - Phi_obs @ B_raw.T
        dof_d = max(2.0, float(n_obs) - 0.5 * float(min(n_obs - 1, self.r)))
        dir_var_g = torch.clamp(torch.sum(res_dir * res_dir, dim=0) / dof_d, min=0.01, max=25.0)
        v_diag = torch.clamp(torch.diag(V_inv), min=1e-8)
        se2 = dir_var_g[:, None] * v_diag[None, :]
        t2 = (B_raw * B_raw) / (se2 + 1e-8)
        c_vec = torch.full((1, self.r), self.cfg.eb_lin, dtype=torch.float32, device=self.device)
        if self.cfg.rff_dim > 0 and self.r > self.r_base:
            c_vec[:, self.r_base :] = self.cfg.eb_rff
        w_mat = torch.clamp(1.0 - c_vec / (1.0 + t2), min=self.cfg.eb_min_weight, max=1.0)
        return B_raw * w_mat

    def _compute_cis_gamma(
        self,
        Theta_path: torch.Tensor,
        obs_idx_t: Optional[torch.Tensor],
        Y_obs: torch.Tensor,
    ) -> float:
        """Estimate cis on-target knockdown/activation residual scaled across observed cis genes."""
        if not self.cfg.use_cis_anchor or self.pert_in_readout is None or obs_idx_t is None:
            return 0.0
        cis_g = self.pert_in_readout[obs_idx_t]
        mask = cis_g >= 0
        n_cis = int(torch.sum(mask).item())
        if n_cis < 2:
            return 0.0
        obs_c = obs_idx_t[mask]
        g_c = cis_g[mask]
        y_c = Y_obs[mask]
        pred_c = (self.Phi[obs_c] @ Theta_path.T)[torch.arange(n_cis, device=self.device), g_c]
        actual_c = y_c[torch.arange(n_cis, device=self.device), g_c]
        res_c = actual_c - pred_c
        return float(torch.clamp(torch.sum(res_c) / (float(n_cis) + 4.0), min=-2.5, max=2.5).item())

    def _add_cis_propagation(
        self,
        Y_pred: torch.Tensor,
        idx_t: Optional[torch.Tensor],
        gamma: float,
        I_minus_W_inv: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate cis impulse through cyclic resolvent (I_d - W_t)^{-1} e_g."""
        if abs(gamma) < 1e-6 or not self.cfg.use_cis_anchor or self.pert_in_readout is None:
            return Y_pred
        g_idx = self.pert_in_readout if idx_t is None else self.pert_in_readout[idx_t]
        mask = g_idx >= 0
        if not bool(torch.any(mask).item()):
            return Y_pred
        Y_out = Y_pred.clone()
        Y_out[mask] = Y_out[mask] + gamma * I_minus_W_inv[:, g_idx[mask]].T
        return Y_out

    def _adapt_prior_loocv(self, Phi_obs: torch.Tensor, Y_obs: torch.Tensor) -> None:
        """Select (p_lin, p_rff) via batched LOO-GCV on observed data while preserving tr(V_t^{-1}) contraction."""
        if not self.cfg.adaptive_prior or self.Theta_src is not None or Phi_obs.shape[0] < 32:
            return
        candidates = (
            (1.15, 4.20),
            (self.cfg.prior_prec, self.cfg.rff_prior_prec),
            (0.58, 2.20),
            (0.42, 1.65),
        )
        inv_var = 1.0 / self.cfg.obs_noise_var
        gram = inv_var * (Phi_obs.T @ Phi_obs) + 1e-5 * torch.eye(
            self.r, dtype=torch.float32, device=self.device
        )
        xy = inv_var * (Y_obs.T @ Phi_obs)

        with torch.no_grad():
            V_0_batch = torch.stack([self._make_prior_matrix(p_l, p_r) for p_l, p_r in candidates], dim=0)
            V_inv_batch = torch.linalg.inv((V_0_batch + gram[None, :, :]).cpu()).to(self.device)
            tr_invs = torch.diagonal(V_inv_batch, dim1=-2, dim2=-1).sum(dim=-1)
            B_cands = torch.matmul(xy[None, :, :], V_inv_batch)
            resid = Y_obs[None, :, :] - torch.matmul(Phi_obs[None, :, :], B_cands.transpose(-1, -2))
            Phi_V = torch.matmul(Phi_obs[None, :, :], V_inv_batch)
            h_diag = inv_var * torch.sum(Phi_V * Phi_obs[None, :, :], dim=-1)
            denom = torch.clamp(1.0 - h_diag, min=0.12)
            loo_mses = torch.mean((resid / denom[:, :, None]) ** 2, dim=(1, 2))
            tr_vals = tr_invs.cpu().tolist()
            mse_vals = loo_mses.cpu().tolist()

        best_mse = float("inf")
        best_pair: Optional[Tuple[float, float]] = None
        for pair, tr_inv, loo_mse in zip(candidates, tr_vals, mse_vals):
            if tr_inv >= self.prev_tr_Vt_inv * 0.995:
                continue
            if loo_mse < best_mse:
                best_mse = loo_mse
                best_pair = pair

        if best_pair is not None:
            self.active_p_lin, self.active_p_rff = best_pair
            self.V_prior_eff = self._make_prior_matrix(*best_pair)

    def _estimate_structural_W(
        self,
        Phi_obs: torch.Tensor,
        Y_obs: torch.Tensor,
        V_prior: torch.Tensor,
        B_prior: torch.Tensor,
        obs_idx_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Cross-fitted 2SLS low-rank cyclic feedback W_t = P_k M_t P_k^T with ||M_t||_2 <= rho_max."""
        n_obs = Phi_obs.shape[0]
        I_d = torch.eye(self.d, dtype=torch.float32, device=self.device)
        if self.cfg.structural_mode == "none" or n_obs < 16:
            return torch.zeros((self.d, self.d), dtype=torch.float32, device=self.device), I_d, 0.0, 0.0, None, None

        # Top-k module subspace P_k strictly from observed responses D_t (small decompositions on CPU LAPACK)
        k = min(self.cfg.max_modules, self.d, max(4, n_obs // 4))
        with torch.no_grad():
            if n_obs < self.d:
                G_y = (Y_obs @ Y_obs.T).cpu()
                _, V_n = torch.linalg.eigh(0.5 * (G_y + G_y.T))
                V_top = torch.flip(V_n[:, -k:], dims=[1]).to(self.device)
                P_k_c, _ = torch.linalg.qr((Y_obs.T @ V_top).cpu())
                P_k = P_k_c.to(self.device)
            else:
                _, _, Vh = torch.linalg.svd(Y_obs.cpu(), full_matrices=False)
                P_k = Vh[:k].T.to(self.device)  # (d, k), orthonormal columns: P_k^T P_k = I_k

        # Interleaved 4-fold splits eliminate chronological covariate shift across rounds
        k_folds = 4
        perm = torch.arange(n_obs, device=self.device)
        fold_val = [perm[f::k_folds] for f in range(k_folds)]
        fold_tr = [perm[(perm % k_folds) != f] for f in range(k_folds)]

        # Stage 1: strong direct prior isolates primary local perturbations; off-target variance flows to residual
        V_dir_prior = 2.5 * V_prior
        has_nonzero_b0 = bool(torch.any(B_prior != 0.0).item())
        B_prior_V = (B_prior @ V_prior) if has_nonzero_b0 else None
        inv_var = 1.0 / self.cfg.obs_noise_var
        eye_r = 1e-5 * torch.eye(self.r, dtype=torch.float32, device=self.device)
        Z_dir_oof = torch.zeros_like(Y_obs)
        fold_cache = []
        fold_no_w_sse_t = torch.zeros((), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            equal_folds = (
                len({int(t.numel()) for t in fold_tr}) == 1
                and len({int(v.numel()) for v in fold_val}) == 1
            )
            if equal_folds:
                Po_b = torch.stack([Phi_obs[t] for t in fold_tr], dim=0)
                Yo_b = torch.stack([Y_obs[t] for t in fold_tr], dim=0)
                Pval_b = torch.stack([Phi_obs[v] for v in fold_val], dim=0)
                gram_b = inv_var * torch.matmul(Po_b.transpose(-1, -2), Po_b) + eye_r[None, :, :]
                xy_b = inv_var * torch.matmul(Yo_b.transpose(-1, -2), Po_b)
                V_dir_inv_b = torch.linalg.inv((V_dir_prior[None, :, :] + gram_b).cpu()).to(self.device)
                rhs_dir_b = (B_prior_V[None, :, :] + xy_b) if B_prior_V is not None else xy_b
                B_dir_b = torch.matmul(rhs_dir_b, V_dir_inv_b)
                Z_val_b = torch.matmul(Pval_b, B_dir_b.transpose(-1, -2))
                for f_idx, val_idx in enumerate(fold_val):
                    Z_dir_oof[val_idx] = Z_val_b[f_idx]

                V_c = V_prior.cpu()
                gram_b_c = gram_b.cpu()
                nu, E_v = torch.linalg.eigh(0.5 * (V_c + V_c.T))
                nu = torch.clamp(nu, min=1e-7)
                V_inv_sqrt = (E_v * torch.rsqrt(nu)[None, :]) @ E_v.T
                H_b = torch.matmul(torch.matmul(V_inv_sqrt[None, :, :], gram_b_c), V_inv_sqrt[None, :, :])
                delta_b_c, U_b_c = torch.linalg.eigh(0.5 * (H_b + H_b.transpose(-1, -2)))
                delta_b_c = torch.clamp(delta_b_c, min=0.0)
                S_r_b_c = torch.matmul(V_inv_sqrt[None, :, :], U_b_c)
                Vi_b_c = torch.matmul(S_r_b_c * (1.0 / (delta_b_c + 1.0))[:, None, :], S_r_b_c.transpose(-1, -2))
                delta_b = delta_b_c.to(self.device)
                S_r_b = S_r_b_c.to(self.device)
                Vi_b = Vi_b_c.to(self.device)
                rhs0_b = (xy_b + B_prior_V[None, :, :]) if B_prior_V is not None else xy_b
                Theta0_b = torch.matmul(rhs0_b, Vi_b)

                for f_idx, (val_idx, tr_idx) in enumerate(zip(fold_val, fold_tr)):
                    Po, Yo = Po_b[f_idx], Yo_b[f_idx]
                    xy_f, S_r_f, delta_f, Vi_f, Theta0_f = (
                        xy_b[f_idx], S_r_b[f_idx], delta_b[f_idx], Vi_b[f_idx], Theta0_b[f_idx]
                    )
                    B0_s = self._shrink_direct_B(Theta0_f, Vi_f, Yo, Po)
                    pred_val0 = Pval_b[f_idx] @ B0_s.T
                    if self.cfg.use_cis_anchor and obs_idx_t is not None:
                        g0 = self._compute_cis_gamma(B0_s, obs_idx_t[tr_idx], Yo)
                        pred_val0 = self._add_cis_propagation(pred_val0, obs_idx_t[val_idx], g0, I_d)
                    res_base_f = Y_obs[val_idx] - pred_val0
                    fold_no_w_sse_t = fold_no_w_sse_t + torch.sum(res_base_f * res_base_f)
                    fold_cache.append((val_idx, tr_idx, Po, Yo, xy_f, S_r_f, delta_f, Vi_f, Theta0_f))
            else:
                for val_idx, tr_idx in zip(fold_val, fold_tr):
                    Po, Yo = Phi_obs[tr_idx], Y_obs[tr_idx]
                    gram_raw = inv_var * (Po.T @ Po) + eye_r
                    xy_f = inv_var * (Yo.T @ Po)
                    V_dir_inv = torch.linalg.inv((V_dir_prior + gram_raw).cpu()).to(self.device)
                    B_dir_f = (B_prior_V + xy_f) @ V_dir_inv if B_prior_V is not None else xy_f @ V_dir_inv
                    Z_dir_oof[val_idx] = Phi_obs[val_idx] @ B_dir_f.T

                    _, S_r_f, delta_f, Vi_f = self._spectral_design_factors(Po, V_prior)
                    Theta0_f = (xy_f + B_prior_V) @ Vi_f if B_prior_V is not None else xy_f @ Vi_f
                    B0_s = self._shrink_direct_B(Theta0_f, Vi_f, Yo, Po)
                    pred_val0 = Phi_obs[val_idx] @ B0_s.T
                    if self.cfg.use_cis_anchor and obs_idx_t is not None:
                        g0 = self._compute_cis_gamma(B0_s, obs_idx_t[tr_idx], Yo)
                        pred_val0 = self._add_cis_propagation(pred_val0, obs_idx_t[val_idx], g0, I_d)
                    res_base_f = Y_obs[val_idx] - pred_val0
                    fold_no_w_sse_t = fold_no_w_sse_t + torch.sum(res_base_f * res_base_f)
                    fold_cache.append((val_idx, tr_idx, Po, Yo, xy_f, S_r_f, delta_f, Vi_f, Theta0_f))

        # Project instruments and residuals into k-dim module space: U_k M^T ~ R_k
        U_k = Z_dir_oof @ P_k
        R_k = (Y_obs - Z_dir_oof) @ P_k

        I_k = torch.eye(k, dtype=torch.float32, device=self.device)
        reg = max(self.cfg.w_ridge, float(n_obs) * 0.08) * I_k
        M_T = torch.linalg.solve((U_k.T @ U_k + reg).cpu(), (U_k.T @ R_k).cpu()).to(self.device)
        M_k = M_T.T
        M_k.fill_diagonal_(0.0)

        if self.cfg.structural_mode == "dag":
            M_k = torch.tril(M_k, diagonal=-1)

        with torch.no_grad():
            svals = torch.linalg.svdvals(M_k.cpu())
            smax = float(svals[0].item()) if svals.numel() > 0 else 0.0
            if smax > self.cfg.rho_max:
                M_k = M_k * (self.cfg.rho_max / (smax + 1e-8))
                smax = self.cfg.rho_max

        if smax < 1e-4:
            return torch.zeros((self.d, self.d), dtype=torch.float32, device=self.device), I_d, 0.0, 0.0, None, None

        # Exact batched Sylvester 4-fold OOF selection over shrinkage weights alpha in {0.20, 0.45, 0.75}
        alphas = (0.20, 0.45, 0.75)
        W_base = P_k @ M_k @ P_k.T
        sse_tensors = [fold_no_w_sse_t]

        with torch.no_grad():
            M_a_all = torch.stack([M_k * a for a in alphas], dim=0)
            ImM_all_c = (I_k[None, :, :] - M_a_all).cpu()
            K_M_all_c = torch.matmul(ImM_all_c.transpose(-1, -2), ImM_all_c)
            mu_all_c, Q_all_c = torch.linalg.eigh(0.5 * (K_M_all_c + K_M_all_c.transpose(-1, -2)))
            mu_all = torch.clamp(mu_all_c, min=1e-7).to(self.device)
            Q_all = Q_all_c.to(self.device)
            ImM_all = ImM_all_c.to(self.device)
            M_res_all = (torch.linalg.inv(ImM_all_c) - torch.eye(k, dtype=torch.float32)[None, :, :]).to(self.device)

            for a_idx, alpha in enumerate(alphas):
                M_a = M_a_all[a_idx]
                W_a = W_base * alpha
                I_minus_W_a = I_d - W_a
                I_minus_W_inv_a = I_d + P_k @ M_res_all[a_idx] @ P_k.T
                Y_dir_all = Y_obs @ I_minus_W_a.T
                mu_a, Q_a, ImM_a = mu_all[a_idx], Q_all[a_idx], ImM_all[a_idx]
                sse_a_t = torch.zeros((), dtype=torch.float32, device=self.device)
                for val_idx, tr_idx, Po, Yo, xy_f, S_r_f, delta_f, Vi_f, Theta0_f in fold_cache:
                    _, B_raw_a = self._solve_sylvester_precomp(
                        xy_f, B_prior_V, S_r_f, delta_f, Theta0_f, P_k, M_a, mu_a, Q_a, ImM_a
                    )
                    B_s_a = self._shrink_direct_B(B_raw_a, Vi_f, Y_dir_all[tr_idx], Po)
                    Theta_f = I_minus_W_inv_a @ B_s_a
                    pred_val = Phi_obs[val_idx] @ Theta_f.T
                    if self.cfg.use_cis_anchor and obs_idx_t is not None:
                        ga = self._compute_cis_gamma(Theta_f, obs_idx_t[tr_idx], Yo)
                        pred_val = self._add_cis_propagation(
                            pred_val, obs_idx_t[val_idx], ga, I_minus_W_inv_a
                        )
                    res_f = Y_obs[val_idx] - pred_val
                    sse_a_t = sse_a_t + torch.sum(res_f * res_f)
                sse_tensors.append(sse_a_t)

        sse_vals = torch.stack(sse_tensors).cpu().tolist()
        best_alpha = 0.0
        best_idx = -1
        best_sse = sse_vals[0] * 0.9998
        for a_idx, (alpha, sse_a) in enumerate(zip(alphas, sse_vals[1:])):
            if sse_a < best_sse:
                best_sse = sse_a
                best_alpha = alpha
                best_idx = a_idx

        if best_alpha == 0.0:
            return torch.zeros((self.d, self.d), dtype=torch.float32, device=self.device), I_d, 0.0, 0.0, None, None

        M_eff = M_a_all[best_idx]
        W_eff = P_k @ M_eff @ P_k.T
        I_minus_W_inv = I_d + P_k @ M_res_all[best_idx] @ P_k.T
        smax_eff = float(torch.linalg.svdvals(M_eff.cpu())[0].item())
        return W_eff, I_minus_W_inv, best_alpha, smax_eff, P_k, M_eff

    def observe(self, batch_indices: np.ndarray | list[int], Y_observed: np.ndarray) -> None:
        """Ingest new interventional batch observations and update cyclic posterior."""
        idx_list = [int(i) for i in batch_indices]
        self.obs_indices.extend(idx_list)
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        self.obs_mask[idx_t] = True

        Y_new = torch.as_tensor(Y_observed, dtype=torch.float32, device=self.device)
        Phi_new = self.Phi[idx_t]
        if self.obs_Y is None:
            self.obs_Y = Y_new
            self.obs_Phi = Phi_new
            self.obs_idx_t = idx_t
        else:
            self.obs_Y = torch.cat([self.obs_Y, Y_new], dim=0)
            self.obs_Phi = torch.cat([self.obs_Phi, Phi_new], dim=0)
            self.obs_idx_t = torch.cat([self.obs_idx_t, idx_t], dim=0)

        self.round_idx += 1
        self.med_y_norm = max(0.5, float(torch.median(torch.linalg.norm(self.obs_Y, dim=1)).item()))

        # Cross-cell-line empirical-Bayes shrinkage with online scale calibration and sample-size decay
        if self.Theta_src is not None and self.V_src_norm is not None:
            with torch.no_grad():
                pred_src = self.obs_Phi @ self.Theta_src.T
                num_s = float(torch.sum(pred_src * self.obs_Y).item())
                den_s = float(torch.sum(pred_src * pred_src).item()) + 1e-6
                beta_tr = float(np.clip(num_s / den_s, 0.0, 4.0))
                cos_sim = float(
                    torch.nn.functional.cosine_similarity(
                        pred_src.reshape(1, -1), self.obs_Y.reshape(1, -1)
                    ).item()
                )
                n_obs_cur = float(self.obs_Y.shape[0])
                pos_cos = max(0.0, cos_sim)
                kappa_t = self.cfg.transfer_tau * (pos_cos ** 1.25) / (1.0 + (n_obs_cur / 36.0) ** 2)
                self.V_prior_eff = self.V_0 + kappa_t * self.V_src_norm
                self.B_prior_eff = ((beta_tr * self.Theta_src) @ (kappa_t * self.V_src_norm)) @ torch.linalg.inv(
                    self.V_prior_eff.cpu()
                ).to(self.device)
        else:
            self._adapt_prior_loocv(self.obs_Phi, self.obs_Y)

        # Estimate low-rank cyclic structural coupling W_t via interleaved 4-fold cross-fitted 2SLS
        self.W_t, self.I_minus_W_inv, self.alpha_w, self.rho_w, self._last_Pk, self._last_Meff = (
            self._estimate_structural_W(
                self.obs_Phi, self.obs_Y, self.V_prior_eff, self.B_prior_eff, self.obs_idx_t
            )
        )
        I_d = torch.eye(self.d, dtype=torch.float32, device=self.device)
        Y_direct = self.obs_Y @ (I_d - self.W_t.T)

        # Exact Kronecker-Sylvester cyclic MAP posterior + non-canceling EB shrinkage on B_t
        with torch.no_grad():
            gram, S_r, delta, self.V_t_inv = self._spectral_design_factors(self.obs_Phi, self.V_prior_eff)
            self.V_t = self.V_prior_eff + gram
            xy = (1.0 / self.cfg.obs_noise_var) * (self.obs_Y.T @ self.obs_Phi)
            B_prior_V = (
                self.B_prior_eff @ self.V_prior_eff
                if bool(torch.any(self.B_prior_eff != 0.0).item())
                else None
            )
            Theta0 = (xy + B_prior_V) @ self.V_t_inv if B_prior_V is not None else xy @ self.V_t_inv
            _, B_raw = self._solve_sylvester_from_factors(
                xy, B_prior_V, S_r, delta, Theta0, self._last_Pk, self._last_Meff
            )
            self.B_t = self._shrink_direct_B(B_raw, self.V_t_inv, Y_direct, self.obs_Phi)
            self.Theta_t = self.I_minus_W_inv @ self.B_t
            self.cis_gamma = self._compute_cis_gamma(self.Theta_t, self.obs_idx_t, self.obs_Y)
            self.prev_tr_Vt_inv = float(torch.trace(self.V_t_inv).item())

            pred_obs = self._add_cis_propagation(
                self.obs_Phi @ self.Theta_t.T, self.obs_idx_t, self.cis_gamma, self.I_minus_W_inv
            )
            n_obs = self.obs_Y.shape[0]
            resid = self.obs_Y - pred_obs
            dof = max(1.0, float(n_obs) - 0.5 * float(min(n_obs - 1, self.r)))
            coord_mse = torch.sum(resid ** 2, dim=0) / dof
            self.coord_var_hat = torch.clamp(coord_mse, min=0.02, max=25.0)
            self.sigma_hat = float(torch.sqrt(torch.mean(self.coord_var_hat)).item())
            resid_proj = resid @ self.target_unit
            self.sigma_proj_hat = float(
                torch.sqrt(torch.clamp(torch.sum(resid_proj ** 2) / dof, min=0.04, max=25.0)).item()
            )

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return posterior mean predictions and per-coordinate predictive std dev directly on self.device."""
        with torch.no_grad():
            Phi_q = self.Phi if indices_t is None else self.Phi[indices_t]
            mean = self._add_cis_propagation(
                Phi_q @ self.Theta_t.T, indices_t, self.cis_gamma, self.I_minus_W_inv
            )
            lev = torch.clamp(torch.sum((Phi_q @ self.V_t_inv) * Phi_q, dim=1), min=0.0)
            std = torch.sqrt(torch.clamp((1.0 + lev)[:, None] * self.coord_var_hat[None, :], min=1e-6))
            return mean, std

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior mean predictions and per-coordinate predictive std dev."""
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, device=self.device)
            mean, std = self.predict_gpu(idx_t)
            return mean.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        """Select batch S_t of size B via rank-1 Woodbury submodular dual control."""
        with torch.no_grad():
            cand_idx = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
            n_cand = int(cand_idx.numel())
            if n_cand <= batch_size:
                return cand_idx.cpu().numpy()

            Phi_c = self.Phi[cand_idx]
            if self.cfg.adaptive_lambda:
                tr_cur = float(torch.trace(self.V_t_inv).item())
                tr_ratio = float((max(tr_cur, 1e-8) / self.tr_V0_inv) ** 0.18)
                raw_lam = self.cfg.lambda_0 * tr_ratio
                lambda_t = min(self.last_lambda_t, raw_lam)
            else:
                lambda_t = self.cfg.lambda_0
            self.last_lambda_t = lambda_t

            V_cur_inv = self.V_t_inv.clone()
            s2 = torch.clamp(torch.sum((Phi_c @ V_cur_inv) * Phi_c, dim=1), min=0.0)

            # Scale-invariant bounded steering utility J(y_hat; y*) + unbiased UCB directional bonus
            if self.round_idx == 0 and self.Theta_src is None and self.cfg.round1_prior_jitter > 0.0:
                gen0 = torch.Generator(device="cpu").manual_seed(self.seed * 7919 + 13)
                prior_sd = torch.sqrt(torch.clamp(torch.diag(V_cur_inv), min=1e-6)).cpu()
                w0 = (torch.randn((self.r,), generator=gen0, dtype=torch.float32) * prior_sd).to(self.device)
                j_pred = (Phi_c @ w0) * self.cfg.round1_prior_jitter
            else:
                Y_pred = self._add_cis_propagation(
                    Phi_c @ self.Theta_t.T, cand_idx, self.cis_gamma, self.I_minus_W_inv
                )
                if self.cfg.c0_adaptive:
                    pred_med = float(torch.median(torch.linalg.norm(Y_pred, dim=1)).item())
                    scale_ratio = float(np.clip(pred_med / (self.med_y_norm + 1e-6), 0.25, 1.0))
                    c0_eff = self.cfg.c0 * scale_ratio
                else:
                    c0_eff = self.cfg.c0
                j_pred = directional_steering_utility(Y_pred, self.target_unit, c0=c0_eff)

            beta_t = self.cfg.beta_0 * float(np.sqrt(np.log(2.0 + (self.round_idx + 1) * batch_size)))
            ucb_bonus = beta_t * min(1.0, self.sigma_proj_hat) * torch.sqrt(s2 + 1e-8)
            u_ctrl = j_pred + ucb_bonus
            # Shift to non-negative modular utility (preserves size-B argmax; Theorem 2 monotone submodular)
            u_ctrl = u_ctrl - torch.min(u_ctrl)

            if not self.cfg.use_eig:
                top_local = torch.topk(u_ctrl, k=batch_size).indices
                return cand_idx[top_local].cpu().numpy()

            if not self.cfg.use_submodular:
                eig_static = 0.5 * torch.log1p(s2 / self.cfg.eig_noise_var)
                score = u_ctrl + lambda_t * eig_static
                top_local = torch.topk(score, k=batch_size).indices
                return cand_idx[top_local].cpu().numpy()

            selected_t = torch.empty(batch_size, dtype=torch.long, device=self.device)
            avail = torch.ones(n_cand, dtype=torch.bool, device=self.device)
            neg_inf = torch.tensor(-1e9, dtype=u_ctrl.dtype, device=self.device)
            eig_var = self.cfg.eig_noise_var

            for b_idx in range(batch_size):
                eig_gain = 0.5 * torch.log1p(torch.clamp(s2, min=0.0) / eig_var)
                total_score = u_ctrl + lambda_t * eig_gain
                total_score = torch.where(avail, total_score, neg_inf)
                best_loc = torch.argmax(total_score)
                selected_t[b_idx] = best_loc
                avail[best_loc] = False

                phi_b = Phi_c[best_loc]
                v = V_cur_inv @ phi_b
                denom = torch.clamp(eig_var + torch.dot(phi_b, v), min=1e-8)
                V_cur_inv = V_cur_inv - torch.outer(v, v) / denom
                q = Phi_c @ v
                s2 = torch.clamp(s2 - (q * q) / denom, min=0.0)

            return cand_idx[selected_t].cpu().numpy()

    def get_diagnostics(self) -> Dict[str, float]:
        with torch.no_grad():
            svals = torch.linalg.eigvalsh(self.V_t.cpu())
            lmin = float(torch.min(svals).item())
            lmax = float(torch.max(svals).item())
            tr_inv = float(torch.trace(self.V_t_inv).item())
            w_norm = float(torch.linalg.norm(self.W_t).item())
            return {
                "lambda_min_Vt": lmin,
                "lambda_max_Vt": lmax,
                "tr_Vt_inv": tr_inv,
                "lambda_t": self.last_lambda_t,
                "sigma_hat": self.sigma_hat,
                "w_fro_norm": w_norm,
                "alpha_w": self.alpha_w,
                "rho_w": self.rho_w,
                "amp_scale": self.amp_scale,
                "p_lin": self.active_p_lin,
                "p_rff": self.active_p_rff,
            }

    def export_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Export learned causal operator and precision matrix for cross-cell-line transfer."""
        return (self.Theta_t * self.amp_scale).detach().cpu().numpy(), self.V_t.detach().cpu().numpy()
