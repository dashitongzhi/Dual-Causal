"""Consistency and submission-readiness verifier for Paper 8 (Dual-Causal)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> None:
    paper_dir = Path(__file__).resolve().parents[1]
    res_path = paper_dir / "results" / "dual_causal_master_results.json"
    tex_path = paper_dir / "manuscript" / "main.tex"
    bib_path = paper_dir / "manuscript" / "references.bib"
    log_path = paper_dir / "manuscript" / "main.log"
    man_pdf = paper_dir / "manuscript" / "main.pdf"
    root_pdf = paper_dir / "Dual-Causal_Active_Intervention_Control_IEEE.pdf"
    fig_dir = paper_dir / "manuscript" / "figures"
    tab_dir = paper_dir / "manuscript" / "tables"

    failures: List[str] = []

    # 1. Master JSON existence and non-smoke completeness
    if not res_path.exists():
        failures.append(f"Missing master results JSON: {res_path}")
    else:
        with open(res_path, "r") as fh:
            master = json.load(fh)
        env = master.get("environment", {})
        if env.get("smoke_mode", True):
            failures.append("dual_causal_master_results.json is still in smoke_mode=True")
        if int(env.get("n_seeds", 0)) < 10:
            failures.append(f"Expected n_seeds >= 10, got {env.get('n_seeds')}")
        total_cells = int(env.get("total_cells_across_cohorts", 0))
        if total_cells != 3046757:
            failures.append(f"Unexpected total_cells_across_cohorts={total_cells} (expected 3046757)")
        req_cohorts = {"K562-Ess", "RPE1-Ess", "K562-GWPS", "Norman-Combo", "Jurkat-Ess", "HepG2-Ess"}
        got_cohorts = set(master.get("main_benchmark", {}).keys())
        if not req_cohorts.issubset(got_cohorts):
            failures.append(f"Missing cohorts in main_benchmark: {sorted(req_cohorts - got_cohorts)}")

    # 2. Required figures and tables
    req_figs = [
        "fig1_dual_causal_architecture.pdf",
        "fig2_learning_regret_curves.pdf",
        "fig3_benchmark_pareto_summary.pdf",
        "fig4_ablation_study.pdf",
        "fig5_cross_cell_line_transfer.pdf",
        "fig6_theory_diagnostics.pdf",
        "fig7_gpu_scaling_latency.pdf",
        "fig8_biological_steering_heatmap.pdf",
    ]
    for f in req_figs:
        fp = fig_dir / f
        if not fp.exists() or fp.stat().st_size < 1024:
            failures.append(f"Missing or empty figure: {fp}")

    req_tabs = [
        "tab1_cohorts.tex",
        "tab2_main_benchmark.tex",
        "tab3_ablations.tex",
        "tab4_transfer.tex",
        "tab5_case_studies.tex",
    ]
    if res_path.exists() and master.get("sensitivity_grid"):
        req_tabs.append("tab6_sensitivity.tex")
    for t in req_tabs:
        tp = tab_dir / t
        if not tp.exists() or tp.stat().st_size < 128:
            failures.append(f"Missing or empty table: {tp}")

    # 3. Manuscript, BibTeX, and Submission/Privacy checks
    if not tex_path.exists():
        failures.append(f"Missing TeX source: {tex_path}")
    else:
        tex_src = tex_path.read_text(encoding="utf-8")
        tex_nocomment = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex_src.splitlines())
        for ph in ("TODO", "TBD", "PLACEHOLDER", "XXX"):
            if re.search(rf"\b{ph}\b", tex_nocomment):
                failures.append(f"Unfilled marker {ph} found in compiled TeX body of main.tex")
        if bib_path.exists():
            bib_src = bib_path.read_text(encoding="utf-8")
            bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib_src))
            cited_groups = re.findall(r"\\cite[tp]?\{([^}]+)\}", tex_src)
            cited_keys = {k.strip() for grp in cited_groups for k in grp.split(",") if k.strip()}
            missing_bib = sorted(cited_keys - bib_keys)
            if missing_bib:
                failures.append(f"Undefined BibTeX citation keys in main.tex: {missing_bib}")
        # Verify numbers from master JSON appear in TeX tables/text when JSON exists
        if res_path.exists():
            combined_tex = tex_src + "\n" + "\n".join(
                (tab_dir / t).read_text(encoding="utf-8")
                for t in req_tabs
                if (tab_dir / t).exists()
            )
            if "3,046,757" not in combined_tex and "3{,}046{,}757" not in combined_tex:
                failures.append("Total cell count 3,046,757 missing from manuscript/tables")
            for cname in ("K562-GWPS", "RPE1-Ess", "K562-Ess", "Jurkat-Ess", "HepG2-Ess", "Norman-Combo"):
                dc_mu = master["main_benchmark"][cname]["summary"]["Dual-Causal"]["cum_regret_mean"]
                if f"{dc_mu:.2f}" not in combined_tex:
                    failures.append(f"Dual-Causal cum_regret {dc_mu:.2f} for {cname} missing in tables/text")

        stress_path = res_path.parent / "dual_causal_theory_stress.json"
        if not stress_path.exists():
            failures.append(f"Missing controlled cyclic-SCM stress JSON: {stress_path}")
        else:
            stress = json.loads(stress_path.read_text(encoding="utf-8"))
            if int(stress.get("environment", {}).get("n_seeds", 0)) < 10:
                failures.append("Controlled cyclic-SCM stress suite must have n_seeds >= 10")
            conf_025 = next((r for r in stress.get("confounding_sweep", []) if abs(float(r["sigma_xi"]) - 0.25) < 1e-6), None)
            wk_rows = stress.get("weak_instrument_sweep") or stress.get("weak_instrument_scaling") or []
            hz_rows = stress.get("horizon_scaling") or stress.get("horizon_sweep") or []
            hz_04 = next((r for r in hz_rows if round(float(r["T"])) == 4), None)
            hz_24 = next((r for r in hz_rows if round(float(r["T"])) == 24), None)
            for label, val, fmt in (
                ("stress conf 0.25 dc_b_rel", conf_025["dc_b_rel_mean"] if conf_025 else None, "{:.3f}"),
                ("stress conf 0.25 ols_b_rel", conf_025["ols_b_rel_mean"] if conf_025 else None, "{:.3f}"),
                ("stress weak min dc_w_rel", min(r["dc_w_rel_mean"] for r in wk_rows) if wk_rows else None, "{:.3f}"),
                ("stress weak max dc_w_rel", max(r["dc_w_rel_mean"] for r in wk_rows) if wk_rows else None, "{:.3f}"),
                ("stress horizon T=4 pq_regret", hz_04["per_query_regret_mean"] if hz_04 else None, "{:.4f}"),
                ("stress horizon T=24 pq_regret", hz_24["per_query_regret_mean"] if hz_24 else None, "{:.4f}"),
            ):
                if val is None or fmt.format(float(val)) not in tex_src:
                    failures.append(f"Controlled SCM metric {label} missing or mismatched in main.tex")

    # 3b. Privacy scrub & public repo / submission completeness checks
    forbidden_tokens = ("Hu" + "go", "/Users/" + "kral")
    self_path = Path(__file__).resolve()
    scan_dirs = ("manuscript", "src", "tests", "submission")
    scan_files = ("README.md", "STUDY_GUIDE_CN.md", "SUBMISSION_GUIDE.md", "colab_dual_causal_benchmark.ipynb")
    for sdir in scan_dirs:
        dpath = paper_dir / sdir
        if not dpath.exists():
            continue
        for fp in dpath.rglob("*"):
            if fp.resolve() == self_path:
                continue
            if fp.is_file() and fp.suffix in (".tex", ".bib", ".py", ".md", ".ipynb", ".txt"):
                txt = fp.read_text(encoding="utf-8", errors="replace")
                for tok in forbidden_tokens:
                    if tok in txt:
                        failures.append(f"Forbidden personal token '{tok}' found in {fp}")
    for fn in scan_files:
        fp = paper_dir / fn
        if not fp.exists():
            failures.append(f"Missing required repo/guide file: {fp}")
        else:
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for tok in forbidden_tokens:
                if tok in txt:
                    failures.append(f"Forbidden personal token '{tok}' found in {fp}")

    for req_sub in (
        paper_dir / "LICENSE",
        paper_dir / "requirements.txt",
        paper_dir / "submission" / "COVER_LETTER_TPAMI.md",
        paper_dir / "submission" / "DECLARATIONS_AND_METADATA.md",
    ):
        if not req_sub.exists() or req_sub.stat().st_size < 64:
            failures.append(f"Missing or empty submission artifact: {req_sub}")

    nb_path = paper_dir / "colab_dual_causal_benchmark.ipynb"
    if nb_path.exists():
        import ast

        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for c_idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code":
                    src_code = "".join(cell.get("source", []))
                    cleaned = "\n".join(
                        ln for ln in src_code.splitlines() if not ln.lstrip().startswith(("!", "%"))
                    )
                    if cleaned.strip():
                        ast.parse(cleaned)
        except Exception as exc:
            failures.append(f"Invalid notebook JSON/AST in {nb_path}: {exc}")

    # 4. LaTeX log verification (page count, overfull, underfull, undefined refs)
    if not log_path.exists():
        failures.append(f"Missing TeX compile log: {log_path}")
    else:
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        m_pages = re.search(r"Output written on .*?\((\d+)\s+pages?", log_txt)
        if not m_pages:
            failures.append("Could not parse output page count from main.log")
        else:
            pages = int(m_pages.group(1))
            if not (12 <= pages <= 14):
                failures.append(f"Page count {pages} outside required IEEEtran Regular Paper range [12, 14]")

        overfulls = re.findall(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)", log_txt)
        bad_overfull = [float(x) for x in overfulls if float(x) > 0.0]
        if bad_overfull:
            failures.append(f"Overfull \\hbox > 0.0pt detected: {bad_overfull}")

        underfull_vbox_10k = len(re.findall(r"Underfull \\vbox \(badness 10000\)", log_txt))
        if underfull_vbox_10k > 0:
            failures.append(f"Detected {underfull_vbox_10k} Underfull \\vbox (badness 10000) warnings")

        bad_underfull_hbox = [int(b) for b in re.findall(r"Underfull \\hbox \(badness (\d+)\)", log_txt) if int(b) >= 3000]
        if bad_underfull_hbox:
            failures.append(f"Detected Underfull \\hbox (badness >= 3000): {bad_underfull_hbox}")

        if "There were undefined citations" in log_txt or "There were undefined references" in log_txt:
            failures.append("Undefined references or citations reported in main.log")

    # 5. Root PDF synchronization
    if not man_pdf.exists() or not root_pdf.exists():
        failures.append("Missing compiled PDF at manuscript/main.pdf or root Dual-Causal_Active_Intervention_Control_IEEE.pdf")
    elif sha256_file(man_pdf) != sha256_file(root_pdf):
        failures.append("SHA-256 mismatch between manuscript/main.pdf and root PDF copy")

    # 6. No stray temporary PNG renders inside paper dir
    stray_pngs = list(paper_dir.glob("*.png")) + list((paper_dir / "manuscript").glob("*.png"))
    if stray_pngs:
        failures.append(f"Stray temporary PNG files remain: {[str(p) for p in stray_pngs]}")

    if failures:
        print("PAPER8_VERIFICATION_FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    print("PAPER8_VERIFICATION_PASSED")


if __name__ == "__main__":
    verify()
