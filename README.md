# Dual-Causal: Closed-Loop Dual Control for Online Causal Discovery and Optimal Perturbation Intervention

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](requirements.txt)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](colab_dual_causal_benchmark.ipynb)

Official reference implementation, theoretical proof appendix, submission package, and full **3,046,757-cell** NVIDIA A100 Perturb-seq benchmark for **Dual-Causal** (targeting *IEEE TPAMI* / *JMLR* / *Nature Computational Science*).

- **Public Repository**: [`https://github.com/dashitongzhi/Dual-Causal`](https://github.com/dashitongzhi/Dual-Causal)
- **Manuscript PDF (14 pages, `IEEEtran`)**: [`Dual-Causal_Active_Intervention_Control_IEEE.pdf`](Dual-Causal_Active_Intervention_Control_IEEE.pdf) (SHA-256 synchronized with `manuscript/main.pdf`, `0` `Overfull \hbox`, `0` `Underfull \vbox 10000`)
- **Submission & Strategy Guide**: [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md) ([`submission/`](submission/))
- **Study & Defense Guide (CN)**: [`STUDY_GUIDE_CN.md`](STUDY_GUIDE_CN.md)

---

## Method Overview

**Dual-Causal** unifies **Fel'dbaum dual control theory**, **cyclic structural causal models (SCMs)**, and **submodular Bayesian optimal experimental design** in an analytical GPU closed-loop controller for Perturb-seq active screening:

1. **Zero-Leakage Biological Priors & Two-Scale Orthogonal RFF (`src/data_loader.py`, `src/dual_causal.py`)**: Prior to observing any perturbation expression matrix $Y$, each perturbation is embedded solely via Enrichr knowledge bases (Hallmark, KEGG, CORUM, Reactome, GO_BP; 8,950 gene sets, `90.0%–94.2%` cohort coverage) into a $32$-dim SVD + log-degree vector augmented with $24$-dim deterministic two-scale QR-orthogonal centered RFFs ($\gamma_{\mathrm{low}}=0.80$, $\gamma_{\mathrm{high}}=1.55$, $\psi(0)=0$, total $r=56$).
2. **Kronecker–Sylvester Cyclic SCM, Prop. 1 2SLS & Woodbury Resolvent**: Within the active $k \le 12$ module subspace $P_k$, interleaved 4-fold cross-fitted 2SLS with internal out-of-fold SSE gating ($\alpha_w \in \{0.0, 0.20, 0.45, 0.75\}$), ridge damping $\gamma_t$, and spectral cap $\sigma_{\max}(M_t) \le \rho_{\max} = 0.72$ guarantees confounding orthogonality and weak-instrument stabilization (**Proposition 1**) when estimating cyclic feedback $W_t = P_k M_t P_k^\top$. Solving the coupled Kronecker–Sylvester Matrix-Normal MAP objective via generalized eigendecomposition avoids $(I_d-W_t)^{-1}(I_d-W_t)$ cancellation (without requiring commutativity), while LOO-GCV block priors, anisotropic elementwise posterior-$t$ Empirical-Bayes shrinkage ($c_{\mathrm{lin}}=0.18, c_{\mathrm{rff}}=0.55$), cis target impulse propagation, and exact $k \times k$ Woodbury resolvents yield calibrated $95\%$ credible intervals (`0.950–0.981`).
3. **Scale-Invariant Steering & Rank-1 Woodbury Submodular Acquisition**: Maximizing $F_t(S) = \sum_{i \in S} u_{\mathrm{ctrl}}(i) + \lambda_t I_t(S)$ with self-attenuating trace schedule $\lambda_t = \min(\lambda_{t-1}, \lambda_0(\mathrm{tr}(V_t^{-1})/\mathrm{tr}(V_0^{-1}))^{0.18})$ ($\lambda_0=0.48$) via Sherman–Morrison rank-1 GPU updates achieves $(1-1/e)$ batch optimality in $O(BNr + Br^2)$ flops and $\tilde{O}(\sqrt{T})$ remaining-pool and global no-replacement top-$TB$ regret (**Theorem 3 & Remark 1**).
4. **Gene-Aligned Scale-Calibrated Cross-Cell-Line Transfer**: Source operators $(\Theta_{\mathrm{src}}, V_{\mathrm{src}}, \mathcal{G}_{\mathrm{src}})$ align onto recipient readout genes by HGNC symbol with Round-0 median norm matching and online non-negative assay gain calibration $\hat{\beta}_{\mathrm{tr}}$, giving error bounded by shared-gene normalized rewiring distance $\Delta_{\mathrm{rew}}$ (**Theorem 4**).

---

## Verified NVIDIA A100 & Controlled Cyclic-SCM Validation

All Perturb-seq tables and benchmark figures trace directly to [`results/dual_causal_master_results.json`](results/dual_causal_master_results.json) executed on an **NVIDIA A100-SXM4-80GB (80 GB HBM2e, TF32)** under strict zero target leakage (with matched-input `35`-epoch A100-tuned `CPA-Active`, `GEARS-Active`, and `2`-layer Pre-LN `scGPT-Adapter`). Separately, ground-truth cyclic-SCM stress tests of **Proposition 1** and **Theorem 3** are logged in [`results/dual_causal_theory_stress.json`](results/dual_causal_theory_stress.json) (`src/run_theory_stress_check.py`, 10-seed CPU suite):

- **`K562-GWPS` (1,989,649 cells, $N=9{,}866$)**: Sweeps **Best Cosine (`0.306 ± 0.074`)**, **Top-10 Recall (`0.160`)**, and **Cumulative Regret (`123.88 ± 35.58`)** (`9.39%` reduction vs.\ Random `136.71`), outperforming all seven baselines with paired Wilcoxon BH-FDR **$q \le 1.44\times 10^{-4}$** (`2.81e-14` vs.\ Random/Pure-EIG, `8.49e-9` GEARS, `4.59e-7` Greedy, `2.09e-6` DCD-FG, `1.44e-4` CPA/scGPT), plus `CI95 = 0.981`.
- **`HepG2-Ess` (144,619 cells, $N=2{,}393$)**: Sweeps **Best Cosine (`0.256 ± 0.148`)**, **Top-10 Recall (`0.233`, `+61.8%` over `scGPT-Adapter`)**, and **Regret (`50.41 ± 14.85`, `14.19%` reduction)**, beating all seven baselines (**$q \le 4.22\times 10^{-4}$**) and all five non-Random baselines in held-out Pearson $R$ (`0.379`, $q \le 1.46\times 10^{-10}$), while recovering exact p53 nucleolar/DNA-repair oracles (`RPL18A` `0.585`, `MCM6` `0.346`).
- **Overall Pareto Leadership & Compact Screens**: Ranks **#1** in cohort-averaged regret reduction over Random (**`7.98%`** vs.\ `7.54%` CPA-Active, `6.91%` Greedy-Exploit, `6.90%` scGPT-Adapter). Leads **`K562-Ess`** (`0.282` cosine, `0.211` recall, `0.249` $R$) and **`Jurkat-Ess`** (`0.256` cosine, `0.096` recall, `0.172` $R$) in discovery/prediction alongside second-best `55.07`/`58.89` regret; on **`Norman-Combo`** (`13.21`), defeats Random/Pure-EIG (`3.67e-5`) and CPA-Active (`6.95e-5`).
- **Convex Sensitivity Optimum & Transfer Validation**: 10-seed sensitivity sweeps exhibit an exact convex U-curve minimum at default $\lambda_0 = 0.48$ on both `K562-GWPS` (`130.14 -> 124.62 -> 124.19 -> 123.88 -> 124.19 -> 125.01`) and `RPE1-Ess` (`62.87 -> 62.44 -> 62.13 -> 62.04 -> 62.53 -> 62.78`). Transfer from `K562-Ess` obeys Theorem 4 monotonically across aligned genes (`RPE1-Ess` $\Delta_{\mathrm{rew}}=1.002 \to +16.6\%$ Rd-1 cosine & `+50.9%` Top-10 recall; `Jurkat-Ess` `1.158 \to +11.3%`; `HepG2-Ess` `1.225 \to +0.33` regret).
- **Controlled Cyclic-SCM Stress Suite (`results/dual_causal_theory_stress.json`, Fig. 6(d))**: Under unmeasured latent confounding $\sigma_\xi \in [0.25, 1.00]$, 4-fold cross-fitted 2SLS cuts direct causal error $\|\hat{B}_T - B^\star\|_F/\|B^\star\|_F$ by **`12.9%–20.3%`** below confounded cyclic OLS (`0.556` vs. `0.698` at $\sigma_\xi=0.25$, $p=9.77\times 10^{-4}$) and lowers counterfactual top-hub clamping error $\mathrm{do}(y_S=0)$ relative to cyclic OLS ($p \le 1.37\times 10^{-2}$ for $\sigma_\xi \le 0.75$) and acyclic `DCD-FG` ($p \le 1.37\times 10^{-2}$ across all $\sigma_\xi$). In weak-instrument regimes ($\kappa_{\mathrm{inst}}=0.10$), ridge damping + holdout gating cuts $\|W_T - W^\star\|_F/\|W^\star\|_F$ by **`-26.7%`** vs. unregularized 2SLS ($p=9.77\times 10^{-4}$); horizon scaling $T=4 \to 24$ ($B=8$) reduces per-query no-replacement regret $R_T^{\mathrm{nr}}/(TB)$ monotonically by **`-45.0%`** (`0.3011 -> 0.1655`).
- **Exclusive `0%`-Idle A100 Scalability ($N=500 \to 9{,}866$)**: Runs in **`57.49–64.05 ms`** per round (**`60.97 ms`** at $N=9{,}866$) and **`47.32 MB`** peak VRAM — **`4.03×` faster** than `scGPT-Adapter` (`245.46 ms`, `845.19 MB`, **`17.86×` memory savings**), **`3.00×` faster** than `GEARS-Active` (`183.01 ms`), and **`1.62×` faster** than `CPA-Active` (`99.02 ms`).

---

## Repository Structure & Quick Verification

```text
Dual-Causal/
├── LICENSE                                         # MIT License
├── requirements.txt                                # Minimal reproducible Python dependencies
├── README.md                                       # Project overview and reproduction commands
├── SUBMISSION_GUIDE.md                             # Journal targeting, checklist, and reviewer Q&A
├── STUDY_GUIDE_CN.md                               # Detailed Chinese formula-by-formula study guide
├── colab_dual_causal_benchmark.ipynb               # Self-contained Google Colab GPU quickstart
├── Dual-Causal_Active_Intervention_Control_IEEE.pdf # 14-page compiled IEEEtran paper
├── submission/
│   ├── COVER_LETTER_TPAMI.md                       # Ready-to-send cover letter with adaptation notes
│   └── DECLARATIONS_AND_METADATA.md                # TPAMI / NatComputSci abstracts & CRediT statements
├── manuscript/
│   ├── main.tex                                    # IEEEtran manuscript + Appendix A proofs
│   ├── references.bib                              # Verified 50-entry BibTeX database
│   ├── figures/                                    # 8 vector PDF figures (fig1..fig8)
│   └── tables/                                     # 6 auto-generated LaTeX tables (tab1..tab6)
├── results/
│   ├── dual_causal_master_results.json             # Complete 10-seed A100 experimental logs
│   └── dual_causal_theory_stress.json              # 10-seed CPU controlled cyclic-SCM stress suite
├── src/
│   ├── data_loader.py                              # Zero-leakage Enrichr SVD priors & cohort loaders
│   ├── dual_causal.py                              # Kronecker-Sylvester cyclic SCM + Woodbury controller
│   ├── baselines.py                                # 7 baselines & 5 ablation variants
│   ├── run_dual_causal_suite.py                    # End-to-end 4-suite + sensitivity + scaling runner
│   ├── run_theory_stress_check.py                  # Controlled cyclic-SCM stress suite (Prop. 1 & Thm. 3)
│   ├── make_assets.py                              # Regenerates all 8 figures and 6 LaTeX tables
│   └── verify_paper.py                             # Artifact, metric parity, LaTeX, and privacy verifier
└── tests/
    └── smoke_test.py                               # Fast offline closed-loop & stress regression suite
```

### Portable Local Commands

```sh
# 1. Install dependencies (Python >= 3.10, PyTorch CUDA/CPU)
pip install -r requirements.txt

# 2. (Optional) Re-run 10-seed CPU controlled cyclic-SCM stress suite
PYTHONPATH=src python -B src/run_theory_stress_check.py --n-seeds 10

# 3. Regenerate all 8 vector PDF figures and 6 LaTeX tables from results JSONs
PYTHONPATH=src python -W error -B src/make_assets.py

# 4. Compile 14-page IEEEtran PDF and sync root copy
cd manuscript && tectonic --keep-logs -C main.tex && cp main.pdf ../Dual-Causal_Active_Intervention_Control_IEEE.pdf && cd ..

# 5. Run offline closed-loop unit/smoke tests and full consistency verification
PYTHONPATH=src python -B tests/smoke_test.py
PYTHONPATH=src python -B src/verify_paper.py
```

Running the full 6-cohort real Perturb-seq benchmark on GPU via [`src/run_dual_causal_suite.py`](src/run_dual_causal_suite.py) assumes real `.h5ad` / `.npz` Perturb-seq files prepared under a configurable `--data-dir` (see `colab_dual_causal_benchmark.ipynb`).
