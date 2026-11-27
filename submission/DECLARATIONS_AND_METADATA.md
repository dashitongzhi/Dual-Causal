# Submission Metadata, Abstracts, and Declarations (`Dual-Causal`)

> Replace all `[TODO(PERSONAL_INFO): ...]` fields before final journal portal submission.

---

## 1. Plain-Text Abstracts

### IEEE TPAMI / JMLR Abstract (`<= 200` words; current: 173 words)
Active perturbation screening must jointly identify an unknown cellular causal response operator and steer transcriptomes toward desired target states under tight assay budgets. Open-loop deep predictors do not prioritize informative interventions, pure experimental design targets peripheral genes without phenotypic alignment, and acyclic causal learners overlook homeostatic feedback. We introduce Dual-Causal, a closed-loop dual-control framework evaluated across 3,046,757 single cells from six real Perturb-seq cohorts spanning K562, RPE1, Jurkat, HepG2, and combinatorial CRISPRa screens. Combining a cross-fitted low-rank cyclic structural causal model, a Kronecker-Sylvester Matrix-Normal posterior over zero-leakage priors, elementwise empirical-Bayes shrinkage, and rank-1 Woodbury submodular dual acquisition, Dual-Causal guarantees resolvent stability, (1-1/e) batch optimality, sublinear directional regret, and rewiring-bounded cross-lineage transfer. Across 10 seeds and 8 target programs on an NVIDIA A100 GPU, Dual-Causal outperforms all seven baselines on genome-wide K562-GWPS (123.88 regret, q <= 1.44e-4) and HepG2-Ess (50.41 regret, q <= 4.22e-4), leads cohort-averaged regret savings (7.98%), and runs in 60.97 ms per round using 47.3 MB peak VRAM.

### Nature Computational Science Abstract (`<= 150` words; current: 132 words)
Closed-loop functional genomics screens require choosing small batches of unprofiled genetic perturbations that both map causal gene regulation and drive transcriptomes toward desired phenotypes. Here we present Dual-Causal, an analytical dual-control framework combining a cross-fitted low-rank cyclic structural causal model, a Kronecker-Sylvester conjugate posterior over zero-leakage biological priors, rank-1 Woodbury submodular batch selection, and gene-aligned cross-cell-line transfer. Evaluated across 3,046,757 single cells from six Perturb-seq screens on an NVIDIA A100 GPU, Dual-Causal significantly reduces cumulative directional regret below seven baselines, including tuned neural surrogates, on genome-wide K562-GWPS (q <= 1.44e-4) and HepG2-Ess (q <= 4.22e-4), improves cold-start cross-lineage alignment by up to 16.6% according to operator rewiring distance, and executes in 60.97 ms per round with 47.3 MB VRAM alongside finite-sample stability, submodular optimality, and regret guarantees.

---

## 2. Classification & Keywords
- **Keywords:** Dual control, cyclic structural causal models, Bayesian experimental design, submodular optimization, linear bandits, Perturb-seq, active perturbation screening.
- **IEEE Taxonomy Terms:** Pattern analysis, Causal inference, Optimal control, Experimental design, Bioinformatics.
- **MSC 2020 (JMLR):** 62F15 (Bayesian inference), 68T05 (Learning and adaptive systems), 93C40 (Adaptive control systems), 92C42 (Systems biology).

---

## 3. Data and Code Availability
All single-cell CRISPR Perturb-seq datasets analyzed in this study are publicly available from their original repositories: Replogle et al. (*Cell* 2022) `K562_essential`, `RPE1_essential`, and `K562_gwps`; Norman et al. (*Science* 2019) combinatorial CRISPRa screen; Nadig et al. (*Nature Genetics* 2025) `Jurkat` and `HepG2` essentiality summary statistics; and Enrichr / MSigDB Hallmark pathway collections. All implementation source code, baseline wrappers, GPU benchmark scripts, reproducible Jupyter notebooks, and aggregated experimental logs (`results/dual_causal_master_results.json`) are publicly released under the MIT License at `https://github.com/dashitongzhi/Dual-Causal`.

---

## 4. Competing Interests, Ethics, Funding, and Author Contributions (CRediT)
- **Competing Interests:** The authors declare no competing financial or non-financial interests.
- **Ethics Statement:** This study analyzes exclusively de-identified, publicly available Perturb-seq cell-line datasets and requires no new human or animal subjects approval.
- **Funding:** [TODO(PERSONAL_INFO): Specify grant agency and award number(s), or state "No external funding was received for this study."]
- **CRediT Author Contributions:** [TODO(PERSONAL_INFO): Author Full Name] — Conceptualization, Methodology, Formal analysis, Software, Validation, Visualization, Writing – original draft, Writing – review & editing.
