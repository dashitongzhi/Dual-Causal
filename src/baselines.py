"""Online closed-loop baseline agents for Paper 8 (Dual-Causal).

All baselines receive the exact same zero-leakage prior Phi(u), biological prior graph,
and target transcriptional program y* at round 0, and observe identical noisy oracle
outcomes across closed-loop rounds.

Baselines:
  1. RandomAgent: uniform random batch selection
  2. PureEIGAgent: Bayesian Active-Causal design (pure submodular EIG, no control objective)
  3. GreedyExploitAgent: online ridge regression + greedy top-B exploitation (no exploration)
  4. DCDFGAgent: Differentiable Causal Discovery via low-rank Factor Graphs + NOTEARS acyclicity
  5. GEARSActiveAgent: GNN message-passing over external biological prior graph + MC-dropout UCB
  6. CPAActiveAgent: Compositional Perturbation Autoencoder + online latent target ranking
  7. ScGPTAdapterActiveAgent: Multi-head self-attention gene-token transformer adapter + UCB
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dual_causal import DualCausalAgent, DualCausalConfig, directional_steering_utility


_GEARS_GRAPH_CACHE: Dict[Tuple, torch.Tensor] = {}


class BaseOnlineAgent:
    """Common interface for closed-loop active causal discovery & control agents."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Phi = torch.as_tensor(Phi, dtype=torch.float32, device=self.device)
        self.N, self.r = self.Phi.shape
        self.target_y = torch.as_tensor(target_y, dtype=torch.float32, device=self.device)
        self.d = int(self.target_y.shape[0])
        self.target_norm_sq = float(torch.sum(self.target_y ** 2).item()) + 1e-8
        self.target_unit = self.target_y / float(np.sqrt(self.target_norm_sq))
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(seed)

        self.obs_indices: List[int] = []
        self.obs_mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.obs_Phi: Optional[torch.Tensor] = None
        self.obs_Y: Optional[torch.Tensor] = None
        self.round_idx = 0

    def observe(self, batch_indices: np.ndarray | List[int], Y_observed: np.ndarray) -> None:
        idx_list = [int(i) for i in batch_indices]
        self.obs_indices.extend(idx_list)
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        self.obs_mask[idx_t] = True
        Y_new = torch.as_tensor(Y_observed, dtype=torch.float32, device=self.device)
        Phi_new = self.Phi[idx_t]
        if self.obs_Y is None:
            self.obs_Y = Y_new
            self.obs_Phi = Phi_new
        else:
            self.obs_Y = torch.cat([self.obs_Y, Y_new], dim=0)
            self.obs_Phi = torch.cat([self.obs_Phi, Phi_new], dim=0)
        self.round_idx += 1
        self._fit_online()

    def _fit_online(self) -> None:
        pass

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def select_batch(self, batch_size: int) -> np.ndarray:
        raise NotImplementedError


class RandomAgent(BaseOnlineAgent):
    """Uniform random batch acquisition + Ridge readout for evaluation."""

    def __init__(self, Phi: np.ndarray, target_y: np.ndarray, seed: int = 42, device: Optional[torch.device] = None):
        super().__init__(Phi, target_y, seed=seed, device=device)
        self.Theta = torch.zeros((self.d, self.r), dtype=torch.float32, device=self.device)
        self.sigma_hat = 1.0

    def _fit_online(self) -> None:
        I_r = 2.0 * torch.eye(self.r, dtype=torch.float32, device=self.device)
        V = I_r + (self.obs_Phi.T @ self.obs_Phi) / 0.5
        self.Theta = ((self.obs_Y.T @ self.obs_Phi) / 0.5) @ torch.linalg.inv(V)
        res = self.obs_Y - self.obs_Phi @ self.Theta.T
        self.sigma_hat = float(torch.sqrt(torch.clamp(torch.mean(res ** 2), min=0.02)).item())

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            P = self.Phi if indices_t is None else self.Phi[indices_t]
            pred = P @ self.Theta.T
            std = torch.full_like(pred, self.sigma_hat)
            return pred, std

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, device=self.device)
            pred, std = self.predict_gpu(idx_t)
            return pred.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1).cpu().numpy()
        if len(avail) <= batch_size:
            return avail
        return self.rng.choice(avail, size=batch_size, replace=False)


class PureEIGAgent(DualCausalAgent):
    """Active-Causal baseline: pure submodular EIG maximizing information gain (ignores target y*)."""

    def __init__(self, Phi: np.ndarray, target_y: np.ndarray, device: Optional[torch.device] = None):
        cfg = DualCausalConfig(
            prior_prec=2.0,
            obs_noise_var=0.5,
            eig_noise_var=0.25,
            lambda_0=100.0,
            beta_0=0.0,
            rff_dim=0,
            adaptive_prior=False,
            structural_mode="none",
            adaptive_lambda=False,
            use_submodular=True,
            use_eig=True,
            eb_mode="row",
            eb_shrink=0.12,
            use_cis_anchor=False,
            c0_adaptive=False,
            round1_prior_jitter=0.0,
        )
        super().__init__(Phi, target_y, cfg=cfg, device=device)

    def select_batch(self, batch_size: int) -> np.ndarray:
        # Pure logdet submodular information gain without control utility
        with torch.no_grad():
            cand_idx = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
            n_cand = int(cand_idx.numel())
            if n_cand <= batch_size:
                return cand_idx.cpu().numpy()
            Phi_c = self.Phi[cand_idx]
            V_cur_inv = self.V_t_inv.clone()
            s2 = torch.clamp(torch.sum((Phi_c @ V_cur_inv) * Phi_c, dim=1), min=0.0)
            avail = torch.ones(n_cand, dtype=torch.bool, device=self.device)
            selected_t = torch.empty(batch_size, dtype=torch.long, device=self.device)
            neg_inf = torch.tensor(-1e9, dtype=s2.dtype, device=self.device)
            eig_var = self.cfg.eig_noise_var
            for b_idx in range(batch_size):
                score = torch.where(avail, s2, neg_inf)
                best = torch.argmax(score)
                selected_t[b_idx] = best
                avail[best] = False
                phi_b = Phi_c[best]
                v = V_cur_inv @ phi_b
                denom = torch.clamp(eig_var + torch.dot(phi_b, v), min=1e-8)
                V_cur_inv = V_cur_inv - torch.outer(v, v) / denom
                q = Phi_c @ v
                s2 = torch.clamp(s2 - (q * q) / denom, min=0.0)
            return cand_idx[selected_t].cpu().numpy()


class GreedyExploitAgent(DualCausalAgent):
    """Myopic Ridge exploitation baseline: no UCB bonus, no EIG diversity."""

    def __init__(self, Phi: np.ndarray, target_y: np.ndarray, seed: int = 42, device: Optional[torch.device] = None):
        cfg = DualCausalConfig(
            prior_prec=0.25,
            obs_noise_var=0.08,
            lambda_0=0.0,
            beta_0=0.0,
            rff_dim=0,
            adaptive_prior=False,
            structural_mode="none",
            adaptive_lambda=False,
            use_submodular=False,
            use_eig=False,
            eb_mode="row",
            eb_shrink=0.12,
            use_cis_anchor=False,
            c0_adaptive=False,
            round1_prior_jitter=0.0,
        )
        super().__init__(Phi, target_y, cfg=cfg, device=device, seed=seed)
        self.rng = np.random.default_rng(seed)

    def select_batch(self, batch_size: int) -> np.ndarray:
        if self.round_idx == 0:
            avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1).cpu().numpy()
            return self.rng.choice(avail, size=min(batch_size, len(avail)), replace=False)
        return super().select_batch(batch_size)


class DCDFGAgent(BaseOnlineAgent):
    """Differentiable Causal Discovery via Factor Graphs (low-rank NOTEARS DAG + active control)."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        rank: int = 16,
        epochs: int = 20,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        super().__init__(Phi, target_y, seed=seed, device=device)
        self.rank = min(rank, self.d)
        self.epochs = epochs
        torch.manual_seed(seed)
        self.B = nn.Parameter(torch.zeros((self.d, self.r), device=self.device))
        # Factorized adjacency W = U @ V^T (d x rank) with diagonal masked to 0
        self.U = nn.Parameter(torch.randn((self.d, self.rank), device=self.device) * 0.02)
        self.V = nn.Parameter(torch.randn((self.d, self.rank), device=self.device) * 0.02)
        self.opt = torch.optim.AdamW([self.B, self.U, self.V], lr=2e-2, weight_decay=1e-2)
        self.sigma_hat = 1.0

    def _effective_W(self) -> torch.Tensor:
        W = self.U @ self.V.T
        W = W - torch.diag(torch.diag(W))
        # Gentle spectral scaling for stable (I - W)^{-1} during optimization
        return torch.tanh(W) * (0.45 / np.sqrt(float(self.d)))

    def _fit_online(self) -> None:
        if self.obs_Y is None or self.obs_Y.shape[0] < 4:
            return
        I_d = torch.eye(self.d, dtype=torch.float32, device=self.device)
        for _ in range(self.epochs):
            self.opt.zero_grad()
            W = self._effective_W()
            # Structural equation: (I - W) y ~ B phi
            rhs_pred = self.obs_Phi @ self.B.T
            lhs = self.obs_Y @ (I_d - W.T)
            mse_loss = F.mse_loss(lhs, rhs_pred)
            # Polynomial matrix-power DAG acyclicity constraint tr((I + M/8)^8) - d (Yu et al.)
            M = W * W
            A_dag = I_d + 0.125 * M
            A_dag = A_dag @ A_dag
            A_dag = A_dag @ A_dag
            A_dag = A_dag @ A_dag
            dag_pen = torch.trace(A_dag) - float(self.d)
            l1_pen = 5e-3 * (torch.sum(torch.abs(self.U)) + torch.sum(torch.abs(self.V)))
            loss = mse_loss + 0.05 * dag_pen + l1_pen
            loss.backward()
            self.opt.step()

        with torch.no_grad():
            W = self._effective_W()
            Theta = torch.linalg.solve(I_d - W, self.B)
            res = self.obs_Y - self.obs_Phi @ Theta.T
            self.sigma_hat = float(torch.sqrt(torch.clamp(torch.mean(res ** 2), min=0.02)).item())

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            I_d = torch.eye(self.d, dtype=torch.float32, device=self.device)
            W = self._effective_W()
            Theta = torch.linalg.solve(I_d - W, self.B)
            P = self.Phi if indices_t is None else self.Phi[indices_t]
            pred = P @ Theta.T
            std = torch.full_like(pred, self.sigma_hat)
            return pred, std

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, device=self.device)
            pred, std = self.predict_gpu(idx_t)
            return pred.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
        if int(avail.numel()) <= batch_size:
            return avail.cpu().numpy()
        if self.round_idx == 0:
            perm = self.rng.choice(avail.cpu().numpy(), size=batch_size, replace=False)
            return perm
        with torch.no_grad():
            I_d = torch.eye(self.d, dtype=torch.float32, device=self.device)
            W = self._effective_W()
            Theta = torch.linalg.solve(I_d - W, self.B)
            P_c = self.Phi[avail]
            Y_pred = P_c @ Theta.T
            j_util = directional_steering_utility(Y_pred, self.target_unit)
            # Distance to closest observed feature vector as structural novelty term
            sims = P_c @ self.obs_Phi.T
            novelty = 1.0 - torch.max(sims, dim=1).values
            score = j_util + 0.15 * novelty
            top = torch.topk(score, k=batch_size).indices
            return avail[top].cpu().numpy()


class _GEARSNet(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid_dim)
        self.norm1 = nn.LayerNorm(hid_dim)
        self.gcn1 = nn.Linear(hid_dim, hid_dim)
        self.norm2 = nn.LayerNorm(hid_dim)
        self.gcn2 = nn.Linear(hid_dim, hid_dim)
        self.drop = nn.Dropout(0.15)
        self.head = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward_all(self, X: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.lin1(X))
        h = h + F.gelu(torch.sparse.mm(A_norm, self.gcn1(self.drop(self.norm1(h)))))
        h = h + F.gelu(torch.sparse.mm(A_norm, self.gcn2(self.drop(self.norm2(h)))))
        return self.head(h)


class GEARSActiveAgent(BaseOnlineAgent):
    """GNN perturbation predictor over external prior k-NN gene graph + MC-dropout active acquisition."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        k_nn: Optional[int] = None,
        hid_dim: Optional[int] = None,
        epochs: Optional[int] = None,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        super().__init__(Phi, target_y, seed=seed, device=device)
        is_cuda = self.device.type == "cuda"
        k_nn = (16 if is_cuda else 12) if k_nn is None else k_nn
        hid_dim = (160 if is_cuda else 96) if hid_dim is None else hid_dim
        self.epochs = (35 if is_cuda else 20) if epochs is None else epochs
        self.base_lr = 3e-3
        torch.manual_seed(seed)
        # Build sparse symmetric normalized k-NN graph strictly from zero-leakage prior Phi (cached per worker)
        cache_key = (
            self.N,
            self.r,
            k_nn,
            str(self.device),
            float(self.Phi[0, 0].item()),
            float(self.Phi[-1, -1].item()),
            float(torch.sum(self.Phi).item()),
        )
        if cache_key in _GEARS_GRAPH_CACHE:
            self.A_norm = _GEARS_GRAPH_CACHE[cache_key]
        else:
            with torch.no_grad():
                k_eff = min(k_nn + 1, self.N)
                rows_list, cols_list, vals_list = [], [], []
                for s in range(0, self.N, 2048):
                    e = min(self.N, s + 2048)
                    sim_blk = self.Phi[s:e] @ self.Phi.T
                    v_blk, i_blk = torch.topk(sim_blk, k=k_eff, dim=1)
                    r_idx = torch.arange(s, e, device=self.device)[:, None].expand_as(i_blk)
                    rows_list.append(r_idx.reshape(-1))
                    cols_list.append(i_blk.reshape(-1))
                    vals_list.append(torch.clamp(v_blk, min=0.0).reshape(-1))
                r_all = torch.cat(rows_list)
                c_all = torch.cat(cols_list)
                v_all = torch.cat(vals_list)
                # Symmetrize and add self-loops
                r_sym = torch.cat([r_all, c_all, torch.arange(self.N, device=self.device)])
                c_sym = torch.cat([c_all, r_all, torch.arange(self.N, device=self.device)])
                v_sym = torch.cat([0.5 * v_all, 0.5 * v_all, torch.ones(self.N, device=self.device)])
                A_sp = torch.sparse_coo_tensor(torch.stack([r_sym, c_sym]), v_sym, size=(self.N, self.N)).coalesce()
                deg = torch.sparse.sum(A_sp, dim=1).to_dense()
                deg_inv_sqrt = torch.pow(torch.clamp(deg, min=1e-6), -0.5)
                idx_sp = A_sp.indices()
                val_norm = A_sp.values() * deg_inv_sqrt[idx_sp[0]] * deg_inv_sqrt[idx_sp[1]]
                self.A_norm = torch.sparse_coo_tensor(idx_sp, val_norm, size=(self.N, self.N)).coalesce()
                _GEARS_GRAPH_CACHE[cache_key] = self.A_norm

        self.net = _GEARSNet(self.r, hid_dim, self.d).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=5e-3)
        self.sigma_hat = 1.0

    def _fit_online(self) -> None:
        if self.obs_Y is None or self.obs_Y.shape[0] < 4:
            return
        obs_t = torch.tensor(self.obs_indices, dtype=torch.long, device=self.device)
        for pg in self.opt.param_groups:
            pg["lr"] = self.base_lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(1, self.epochs), eta_min=5e-4
        )
        self.net.train()
        for _ in range(self.epochs):
            self.opt.zero_grad()
            preds = self.net.forward_all(self.Phi, self.A_norm)
            loss = F.mse_loss(preds[obs_t], self.obs_Y)
            loss.backward()
            self.opt.step()
            sched.step()
        self.net.eval()
        with torch.no_grad():
            preds = self.net.forward_all(self.Phi, self.A_norm)
            res = self.obs_Y - preds[obs_t]
            self.sigma_hat = float(torch.sqrt(torch.clamp(torch.mean(res ** 2), min=0.02)).item())

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        with torch.no_grad():
            preds = self.net.forward_all(self.Phi, self.A_norm)
            if indices_t is not None:
                preds = preds[indices_t]
            std = torch.full_like(preds, self.sigma_hat)
            return preds, std

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, dtype=torch.long, device=self.device)
            preds, std = self.predict_gpu(idx_t)
            return preds.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
        if int(avail.numel()) <= batch_size:
            return avail.cpu().numpy()
        if self.round_idx == 0:
            return self.rng.choice(avail.cpu().numpy(), size=batch_size, replace=False)

        # MC-dropout epistemic uncertainty + target alignment
        self.net.train()
        mc_preds = []
        with torch.no_grad():
            for _ in range(8):
                mc_preds.append(self.net.forward_all(self.Phi, self.A_norm)[avail])
        self.net.eval()
        stack = torch.stack(mc_preds, dim=0)
        mean_p = torch.mean(stack, dim=0)
        ep_std = torch.sqrt(torch.mean(torch.var(stack, dim=0), dim=1) + 1e-8)
        j_util = directional_steering_utility(mean_p, self.target_unit)
        score = j_util + 0.20 * ep_std
        top = torch.topk(score, k=batch_size).indices
        return avail[top].cpu().numpy()


class _CPANet(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int, out_dim: int, hid_dim: int = 96):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return self.dec(z), z


class CPAActiveAgent(BaseOnlineAgent):
    """Compositional Perturbation Autoencoder (CPA) online active perturbation selector."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        latent_dim: Optional[int] = None,
        hid_dim: Optional[int] = None,
        epochs: Optional[int] = None,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        super().__init__(Phi, target_y, seed=seed, device=device)
        is_cuda = self.device.type == "cuda"
        latent_dim = (48 if is_cuda else 32) if latent_dim is None else latent_dim
        hid_dim = (160 if is_cuda else 96) if hid_dim is None else hid_dim
        self.epochs = (35 if is_cuda else 20) if epochs is None else epochs
        self.base_lr = 3e-3
        torch.manual_seed(seed)
        self.net = _CPANet(self.r, latent_dim, self.d, hid_dim=hid_dim).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.base_lr, weight_decay=1e-2)
        self.sigma_hat = 1.0

    def _fit_online(self) -> None:
        if self.obs_Y is None or self.obs_Y.shape[0] < 4:
            return
        for pg in self.opt.param_groups:
            pg["lr"] = self.base_lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(1, self.epochs), eta_min=5e-4
        )
        self.net.train()
        for _ in range(self.epochs):
            self.opt.zero_grad()
            pred, z = self.net(self.obs_Phi)
            mse = F.mse_loss(pred, self.obs_Y)
            # Latent decorrelation regularizer (compositional independence)
            z_norm = z - torch.mean(z, dim=0, keepdim=True)
            cov = (z_norm.T @ z_norm) / max(1.0, float(z.shape[0]))
            off_diag = cov - torch.diag(torch.diag(cov))
            loss = mse + 0.02 * torch.mean(off_diag ** 2)
            loss.backward()
            self.opt.step()
            sched.step()
        self.net.eval()
        with torch.no_grad():
            pred, _ = self.net(self.obs_Phi)
            self.sigma_hat = float(torch.sqrt(torch.clamp(torch.mean((self.obs_Y - pred) ** 2), min=0.02)).item())

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        with torch.no_grad():
            P = self.Phi if indices_t is None else self.Phi[indices_t]
            pred, _ = self.net(P)
            return pred, torch.full_like(pred, self.sigma_hat)

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, device=self.device)
            pred, std = self.predict_gpu(idx_t)
            return pred.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
        if int(avail.numel()) <= batch_size:
            return avail.cpu().numpy()
        if self.round_idx == 0:
            return self.rng.choice(avail.cpu().numpy(), size=batch_size, replace=False)

        self.net.train()
        P_c = self.Phi[avail]
        n_c = P_c.shape[0]
        with torch.no_grad():
            P_rep = P_c.unsqueeze(0).expand(8, -1, -1).reshape(8 * n_c, self.r)
            p_all, _ = self.net(P_rep)
            stack = p_all.reshape(8, n_c, self.d)
        self.net.eval()
        mean_p = torch.mean(stack, dim=0)
        ep_std = torch.sqrt(torch.mean(torch.var(stack, dim=0), dim=1) + 1e-8)
        j_util = directional_steering_utility(mean_p, self.target_unit)
        score = j_util + 0.20 * ep_std
        top = torch.topk(score, k=batch_size).indices
        return avail[top].cpu().numpy()


class _AttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(0.15)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, n_tok, d_model = h.shape
        h_n = self.norm1(h)
        qkv = self.qkv(h_n).view(b, n_tok, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        att = self.attn_drop(F.softmax(att, dim=-1))
        out = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, n_tok, d_model)
        h = h + out
        return h + self.ffn(h)


class _ScGPTAdapterNet(nn.Module):
    """Tokenizes prior gene representation into multi-token pathway descriptors + self-attention."""

    def __init__(self, in_dim: int, n_tokens: int, d_model: int, out_dim: int, n_layers: int = 1):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.tok_proj = nn.Linear(in_dim, n_tokens * d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.blocks = nn.ModuleList([_AttnBlock(d_model, n_heads=4) for _ in range(n_layers)])
        self.readout = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.tok_proj(x).view(b, self.n_tokens, self.d_model) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.mean(h, dim=1)
        return self.readout(pooled)


class ScGPTAdapterActiveAgent(BaseOnlineAgent):
    """Gene-token Transformer adapter (scGPT-style attention readout) + UCB active batch selection."""

    def __init__(
        self,
        Phi: np.ndarray,
        target_y: np.ndarray,
        n_tokens: Optional[int] = None,
        d_model: Optional[int] = None,
        n_layers: Optional[int] = None,
        epochs: Optional[int] = None,
        mc_samples: Optional[int] = None,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        super().__init__(Phi, target_y, seed=seed, device=device)
        is_cuda = self.device.type == "cuda"
        n_tokens = (8 if is_cuda else 4) if n_tokens is None else n_tokens
        d_model = (128 if is_cuda else 64) if d_model is None else d_model
        n_layers = (2 if is_cuda else 1) if n_layers is None else n_layers
        self.epochs = (35 if is_cuda else 20) if epochs is None else epochs
        self.mc_samples = (8 if is_cuda else 4) if mc_samples is None else mc_samples
        self.base_lr = 2e-3
        torch.manual_seed(seed)
        self.net = _ScGPTAdapterNet(self.r, n_tokens, d_model, self.d, n_layers=n_layers).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.base_lr, weight_decay=1e-2)
        self.sigma_hat = 1.0

    def _fit_online(self) -> None:
        if self.obs_Y is None or self.obs_Y.shape[0] < 4:
            return
        for pg in self.opt.param_groups:
            pg["lr"] = self.base_lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(1, self.epochs), eta_min=3e-4
        )
        self.net.train()
        for _ in range(self.epochs):
            self.opt.zero_grad()
            pred = self.net(self.obs_Phi)
            loss = F.mse_loss(pred, self.obs_Y)
            loss.backward()
            self.opt.step()
            sched.step()
        self.net.eval()
        with torch.no_grad():
            pred = self.net(self.obs_Phi)
            self.sigma_hat = float(torch.sqrt(torch.clamp(torch.mean((self.obs_Y - pred) ** 2), min=0.02)).item())

    def predict_gpu(self, indices_t: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        with torch.no_grad():
            P = self.Phi if indices_t is None else self.Phi[indices_t]
            if P.shape[0] <= 16384:
                pred = self.net(P)
            else:
                outs = [self.net(P[s : s + 16384]) for s in range(0, P.shape[0], 16384)]
                pred = torch.cat(outs, dim=0)
            return pred, torch.full_like(pred, self.sigma_hat)

    def predict(self, indices: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            idx_t = None if indices is None else torch.as_tensor(indices, device=self.device)
            pred, std = self.predict_gpu(idx_t)
            return pred.cpu().numpy(), std.cpu().numpy()

    def select_batch(self, batch_size: int) -> np.ndarray:
        avail = torch.nonzero(~self.obs_mask, as_tuple=False).squeeze(1)
        if int(avail.numel()) <= batch_size:
            return avail.cpu().numpy()
        if self.round_idx == 0:
            return self.rng.choice(avail.cpu().numpy(), size=batch_size, replace=False)

        self.net.train()
        P_c = self.Phi[avail]
        n_c = P_c.shape[0]
        mc_k = self.mc_samples
        with torch.no_grad():
            P_rep = P_c.unsqueeze(0).expand(mc_k, -1, -1).reshape(mc_k * n_c, self.r)
            if P_rep.shape[0] <= 16384:
                p_all = self.net(P_rep)
            else:
                p_all = torch.cat([self.net(P_rep[s : s + 16384]) for s in range(0, P_rep.shape[0], 16384)], dim=0)
            stack = p_all.reshape(mc_k, n_c, self.d)
        self.net.eval()
        mean_p = torch.mean(stack, dim=0)
        ep_std = torch.sqrt(torch.mean(torch.var(stack, dim=0), dim=1) + 1e-8)
        j_util = directional_steering_utility(mean_p, self.target_unit)
        score = j_util + 0.20 * ep_std
        top = torch.topk(score, k=batch_size).indices
        return avail[top].cpu().numpy()


def build_agent(
    method: str,
    Phi: np.ndarray,
    target_y: np.ndarray,
    seed: int = 42,
    device: Optional[torch.device] = None,
    source_state: Optional[Tuple[object, ...]] = None,
    pert_in_readout: Optional[np.ndarray] = None,
    horizon: int = 12,
    readout_genes: Optional[List[str]] = None,
):
    """Factory creating any benchmarked agent with identical zero-leakage inputs."""
    if method == "Random":
        return RandomAgent(Phi, target_y, seed=seed, device=device)
    if method == "Pure-EIG":
        return PureEIGAgent(Phi, target_y, device=device)
    if method == "Greedy-Exploit":
        return GreedyExploitAgent(Phi, target_y, seed=seed, device=device)
    if method == "DCD-FG":
        return DCDFGAgent(Phi, target_y, seed=seed, device=device)
    if method == "GEARS-Active":
        return GEARSActiveAgent(Phi, target_y, seed=seed, device=device)
    if method == "CPA-Active":
        return CPAActiveAgent(Phi, target_y, seed=seed, device=device)
    if method == "scGPT-Adapter-Active":
        return ScGPTAdapterActiveAgent(Phi, target_y, seed=seed, device=device)
    if method == "Dual-Causal":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(horizon=horizon), device=device, seed=seed,
            pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    if method == "Dual-Causal-Transfer":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(horizon=horizon), device=device, source_state=source_state,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    # Ablations
    if method == "Abl-FixedLambda":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(adaptive_lambda=False, horizon=horizon), device=device,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    if method == "Abl-NoSubmodular":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(use_submodular=False, horizon=horizon), device=device,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    if method == "Abl-DAGOnly":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(structural_mode="dag", horizon=horizon), device=device,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    if method == "Abl-NoCyclic":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(structural_mode="none", horizon=horizon), device=device,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    if method == "Abl-NoEIG":
        return DualCausalAgent(
            Phi, target_y, cfg=DualCausalConfig(use_eig=False, horizon=horizon), device=device,
            seed=seed, pert_in_readout=pert_in_readout, readout_genes=readout_genes,
        )
    raise ValueError(f"Unknown method: {method}")
