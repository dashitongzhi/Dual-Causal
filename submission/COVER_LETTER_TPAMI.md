# Cover Letter — *IEEE Transactions on Pattern Analysis and Machine Intelligence* (TPAMI)

> **Instructions**: Replace every `[TODO(PERSONAL_INFO): ...]` placeholder before exporting to PDF or pasting into ScholarOne Manuscripts. Adaptation notes for *JMLR* and *Nature Computational Science* appear at the bottom of this file.

---

[TODO(PERSONAL_INFO): Date, e.g., November 27, 2026]

Editor-in-Chief  
*IEEE Transactions on Pattern Analysis and Machine Intelligence*

Dear Editor-in-Chief,

Please find enclosed our manuscript titled **"Closed-Loop Dual Control for Online Causal Discovery and Optimal Perturbation Intervention"** for consideration as a Regular Paper in *IEEE Transactions on Pattern Analysis and Machine Intelligence*.

Modern active perturbation biology poses a coupled pattern-identification and optimal-control challenge: under tight experimental round budgets across libraries approaching $N \approx 10^4$ unprofiled genetic perturbations, an automated agent must simultaneously infer an unknown high-dimensional cellular response operator and steer transcriptomes toward desired target programs. Open-loop deep perturbation predictors lack principled acquisition policies, pure Bayesian experimental design wastes budget on peripheral knockdowns uncorrelated with therapeutic goals, and acyclic causal discovery ignores homeostatic regulatory feedback loops.

We introduce **Dual-Causal**, an analytical closed-loop framework unifying Fel'dbaum dual control, cyclic structural causal modeling, and submodular experimental design:

1. **Kronecker–Sylvester Low-Rank Cyclic SCM & Resolvent:** Decomposing total perturbation response as $\Theta = (I_d - W_t)^{-1} B$ inside a low-rank module subspace, we eliminate simultaneous-equation bias via four-fold cross-fitted two-stage least squares, solve a non-canceling coupled Kronecker–Sylvester Matrix-Normal MAP objective over zero-leakage Enrichr biological priors and centered two-scale orthogonal RFF features ($r=56$), and apply anisotropic empirical-Bayes coordinate shrinkage paired with an exact $k \times k$ Woodbury resolvent ($k \le 12$).
2. **Submodular Dual Acquisition & Finite-Sample Guarantees:** Coupling bounded scale-invariant directional utility with self-attenuating Gaussian mutual information ($\lambda_t \propto \mathrm{tr}(V_t^{-1})^{0.18}$), rank-1 Sherman–Morrison greedy batch selection achieves $(1-1/e)$ optimality in $O(BNr + Br^2)$ flops. We prove resolvent stability and posterior contraction (Theorem 1), submodularity (Theorem 2), $O(\sqrt{rdBT\ln T} + \lambda_0 r \ln(TB))$ directional regret (Theorem 3), and rewiring-controlled cross-lineage transfer (Theorem 4).
3. **Million-Cell Real Perturb-seq Validation on A100 GPU:** Across $3{,}046{,}757$ single cells from six public screens (`K562-Ess`, `RPE1-Ess`, `K562-GWPS`, `Norman-Combo`, `Jurkat-Ess`, `HepG2-Ess`; $10$ seeds $\times$ $8$ Hallmark targets per cohort), Dual-Causal sweeps Best Cosine, Top-10 Regulator Recall, and Cumulative Regret over all seven baselines (including $35$-epoch A100-tuned `CPA-Active`, `GEARS-Active`, and `2`-layer `scGPT-Adapter`) on both genome-wide `K562-GWPS` ($N=9{,}866$, $q \le 1.44\times 10^{-4}$) and `HepG2-Ess` ($q \le 4.22\times 10^{-4}$, $0.233$ recall). It leads cohort-averaged regret reduction ($7.98\%$), maintains calibrated $95\%$ uncertainty intervals ($0.950$--$0.981$), validates monotonic shared-gene rewiring transfer across human lineages, and runs in $60.97$\,ms per round at $N=9{,}866$ using $47.32$\,MB peak VRAM ($4.03\times$ faster and $17.86\times$ lower memory than `scGPT-Adapter`).

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the submission, and source code, reproducible Colab notebooks, and benchmark scripts are publicly available at `https://github.com/dashitongzhi/Dual-Causal`.

Thank you for your consideration.

Sincerely,

[TODO(PERSONAL_INFO): Author Full Name]  
[TODO(PERSONAL_INFO): Title / Position, Department, University / Institution]  
[TODO(PERSONAL_INFO): Institutional Email | ORCID: 0000-0000-0000-0000]

---

### Adaptation Notes for Alternative Targets
- **For *JMLR*:** Replace the opening addressee with *"Action Editors and Editors-in-Chief, Journal of Machine Learning Research"*, highlight the rigorous proofs of Theorems 1–4 in Appendix A, the exact convex U-curve sensitivity minimum at default $\lambda_0=0.48$ across two cohorts, and the MIT-licensed codebase with offline regression tests.
- **For *Nature Computational Science*:** Emphasize how zero-leakage biological priors enable real-time closed-loop CRISPR screening over $3.05\times 10^6$ cells, recovering canonical ribosomal-nucleolar p53 (`RPL18A`), DNA repair (`MCM6`, `XRCC5`), and pioneer synergy (`FOXA1+HOXB9`) regulators online without expression target leakage.
