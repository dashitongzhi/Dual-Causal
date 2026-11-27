# Paper 8 (`Dual-Causal`) 投稿操作与顶刊战略指南

> **状态总览**：除作者个人实名与基金信息（以 `TODO(PERSONAL_INFO)` 标注）外，全套手稿、10 种子 A100 实测产物、开源仓库与多顶刊投稿附件均已**100% 就绪**：
> - **公开代码仓**：[`https://github.com/dashitongzhi/Dual-Causal`](https://github.com/dashitongzhi/Dual-Causal)
> - **14 页 `IEEEtran` 终稿 PDF**：[`Dual-Causal_Active_Intervention_Control_IEEE.pdf`](Dual-Causal_Active_Intervention_Control_IEEE.pdf)（与 `manuscript/main.pdf` 保持 SHA-256 一致，`0` `Overfull \hbox` / `0` `Underfull \vbox 10000` / 严格全零日志告警）
> - **Cover Letter 与元数据**：[`submission/COVER_LETTER_TPAMI.md`](submission/COVER_LETTER_TPAMI.md)、[`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)
> - **一键 Colab 复现 Notebook**：[`colab_dual_causal_benchmark.ipynb`](colab_dual_causal_benchmark.ipynb)

---

## 一、投前三分钟个人实名信息替换清单（`TODO(PERSONAL_INFO)`）

在正式向投稿系统（ScholarOne Manuscripts / JMLR / Nature Springer）提交前，请检索并替换以下文件中的 `TODO(PERSONAL_INFO)` 占位符：

1. [`manuscript/main.tex`](manuscript/main.tex)（第 36–46 行）：
   - `\author{[Author Full Name]...}`：替换为真实署名。
   - `\thanks{...}`：填写单位、院系、城市/邮编、国家、真实联系邮箱、ORCID；如有基金资助填写基金号，否则删除资助句。
   - `\markboth{...}{[Author Surname]: ...}`：如投 *IEEE TPAMI*，保留期刊名并替换 `[Author Surname]`（如使用双面页眉）；如改投 *JMLR* 或 *Nat. Comput. Sci.*，切换对应期刊官方模板。
2. [`submission/COVER_LETTER_TPAMI.md`](submission/COVER_LETTER_TPAMI.md)：填写真实通信作者姓名、职称、单位、邮箱及日期，按目标刊选用正文模板。
3. [`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)：补充作者 CRediT 贡献、资助信息与利益冲突确认。

替换完成后，在项目根目录运行以下命令重编 PDF 并校验证据零误差：

```sh
PYTHONPATH=src python -W error -B src/make_assets.py
cd manuscript && tectonic --keep-logs main.tex && cp main.pdf ../Dual-Causal_Active_Intervention_Control_IEEE.pdf && cd ..
PYTHONPATH=src python -B tests/smoke_test.py && python -B src/verify_paper.py
```

上传 ScholarOne（*IEEE TPAMI* / *TCYB* / *TNNLS*）的 LaTeX Source 包应包含：[`manuscript/main.tex`](manuscript/main.tex)、[`manuscript/references.bib`](manuscript/references.bib)、[`manuscript/figures/`](manuscript/figures/) 与 [`manuscript/tables/`](manuscript/tables/)。

---

## 二、分层目标顶刊投递策略

| 优先级 | 目标期刊 | 适配度与核心卖点 | 模板 / 版面要求 | 初审与送审焦点 |
|---|---|---|---|---|
| **首选主冲 (1st)** | ***IEEE Transactions on Pattern Analysis and Machine Intelligence* (TPAMI)** | 完美契合“高维模式分析 + 在线因果结构发现 + 严格理论证明（Proposition 1 + Theorems 1–4 + Remark 1）+ 百万级真实生物表型与受控 SCM 压力评估” | `IEEEtran` 双栏 Regular Paper（当前 **14 页**，直接可投；常规免费页上限 12 页，14 页需少量超页版面费，亦可按需精简附录至补充材料 PDF） | Highlight 贡献：Kronecker–Sylvester 循环 SCM、Prop. 1 抗混淆 2SLS、$(1-1/e)$ Woodbury 次模控制、`K562-GWPS` 全胜 7 基线（$q\le 1.44\times 10^{-4}$）与 `60.97 ms` / `47.3 MB` A100 扩展性 |
| **同档理论顶刊 (2nd)** | ***Journal of Machine Learning Research* (JMLR)** | 极度看重完整的 Appendix 数学证明（无交换假设 Sylvester 分解、AM--GM EB 漂移、批内 Elliptical Potential 引理、无放回/静态后悔注记）、清晰算法 1 与全开源复现 | 需转为 `jmlr2e` 单栏模板（无严格 14 页限制，Theorem 3 对偶后悔与 Sylvester 闭式求解可充分展开） | 突出 Prop. 1、Theorem 3 严格证明与默认 $\lambda_0=0.48$ 双队列严格凸 U 曲线极小值 |
| **交叉学科旗舰 (3rd)** | ***Nature Computational Science*** | 高影响计算生物学闭环实验设计平台，覆盖 `3,046,757` 细胞、6 大真实 Perturb-seq 队列与无泄露基因靶点重现 | 需转为 Springer Nature LaTeX 模板（摘要严格 `<=150` 词，已备于 `DECLARATIONS_AND_METADATA.md`） | 强调零目标泄露生物先验、`HepG2-Ess` 核仁应激 `RPL18A`/`MCM6`、`Norman-Combo` `FOXA1+HOXB9` 及跨细胞系基因对齐重布线定律 |
| **稳妥双刊备选 (4th)** | ***IEEE TCYB* / *IEEE TNNLS*** | 控制论、神经学习系统与闭环自适应控制核心顶刊 | 现有 `IEEEtran` **14 页**模板零改造成本 | 如若在 TPAMI 遇到偏重计算机视觉审稿池分流，可直接转投 *IEEE TNNLS* 或 *IEEE TCYB* |

---

## 三、与工作区其余 7 篇论文的学术区隔（Portfolio Separation）

为确保独立性并彻底规避任何多篇论文审稿重叠或自我抄袭风险，Paper 8 在问题定义、数学模型、数据集与基线层面与本工作区前序论文保持严格正交：
1. **vs. Paper 3 (`KGC-MPC`)**：Paper 3 研究静态离线拟合 Koopman 线性化动力系统上的多步确定性/鲁棒**药物剂量安全管预测控制（Tube-MPC）**；Paper 8 (`Dual-Causal`) 研究在**未知离散基因池（$N\approx 10^4$）与零靶点表达泄露前提下**，逐轮决定“接下来对哪些基因做 wet-lab CRISPR 扰动”的**在线 Fel'dbaum 对偶控制 + 循环结构因果发现 + 次模实验设计**。两篇论文的数据协议（`Sci-Plex` 给药剂量动力学 vs. 6 队列 305 万细胞 `Replogle/Nadig/Norman` CRISPR 扰动闭环选批）、核心数学（Schur-Koopman FISTA-AL vs. Kronecker-Sylvester 2SLS + Matrix-Normal + Woodbury 次模）、定理与基线完全不同。
2. **vs. Papers 1, 2, 4, 5, 6, 7**：分别聚焦不完备多组学插补（P1）、双闭环 Stiefel-PI 多视图谱聚类（P2）、空间转录组有向网络牵制（P4）、Gramian 可观 UIO 状态观测器（P5）、随机最优传输 Schrödinger Bridge CBF（P6）与 Port-Hamiltonian PAC-Bayes 收缩控制（P7），研究对象与方法体系无任何重叠。

---

## 四、高频顶刊审稿质疑预判与标准回复口径

1. **Q1（创新深度）：直接回归 $(I_d-W_t)\hat{\Theta}_0$ 为什么不能替代耦合求解？Kronecker–Sylvester 解法带来了什么本质改进？**
   - **回复口径**：若用固定先验分别拟合无环最小二乘 $\hat{\Theta}_0$，再以 $(I_d - W_t)\hat{\Theta}_0$ 作为直接效应并在预测时乘回 $(I_d - W_t)^{-1}$，两者在代数上精确抵消回 $\hat{\Theta}_0$，完全丧失循环矩阵正则效果。我们在第 III-C 节严格求解耦合先验目标 $\min_\Theta \frac{1}{2\sigma^2}\|Y-\Phi\Theta^\top\|_F^2 + \frac{1}{2}\|(I_d-W_t)\Theta-B_0^{\mathrm{eff}}\|_{V_0^{\mathrm{eff}}}^2$，利用 $(G_t, V_0^{\mathrm{eff}})$ 广义特征分解与模块正交投影 $P_k$，将高维 Sylvester 方程化简为 $k \times k$ 特征分解与 $O(kr(d+k))$ 闭式解（Eqs. 5–7），并在 $B_{\mathrm{raw}}$ 上施加不抵消的各向异性后验-$t$ 经验贝叶斯收缩（$c_{\mathrm{lin}}=0.18, c_{\mathrm{rff}}=0.55$）。
2. **Q2（小队列对比）：为什么 `Dual-Causal` 在全基因组 `K562-GWPS` 和 `HepG2-Ess` 全胜，但在紧凑型 `K562-Ess`/`RPE1-Ess` 上遗憾略高于 `CPA-Active`？**
   - **回复口径**：第 VI-A 与 VII 节已坦诚分析尺度分化机制：当候选池约 `2,000` 个强表型必需基因时，约 `8%` 预算内的样本几乎全为强阳性扰动，`35`-epoch `LayerNorm` 自编码器有足够密度拟合共享非线性特征；而在 `9,866` 基因全基因组筛查中大量非必需基因表现中性稀疏信号，`CPA`/`GEARS`/`scGPT-Adapter` 均面临数据稀疏与校准崩溃（`GEARS` 95% 区间覆盖率跌至 `0.823–0.837`），此时 `Dual-Causal` 的共轭 Matrix-Normal 结构与 Woodbury EIG 展现出绝对统计优势（$q \le 1.44\times 10^{-4}$），同时节省 **$17.86\times$** 显存、提速 **$4.03\times$**。
3. **Q3（消融一致性）：`Abl-NoCyclic` 和 `Dual-Causal` 在部分队列接近，循环反馈是否冗余？**
   - **回复口径**：受限于主动筛查仅 $n_t \le 384$ 个样本且内部启用严格 4 折折外 SSE 安全门控（只在泛化误差严格下降时激活 $\alpha_w > 0$，保证闭环有界），模型有意识地避免在噪声主导时过拟合反馈环。即便如此，在 `RPE1-Ess` 上完整 `Dual-Causal` 仍取得 6 变体中最低后悔（`62.04`）与最高 Top-10 召回（`0.116`），且在 `Jurkat-Ess` 上显著提升样本外因果预测 Pearson $R$（`0.172 vs. 0.168`, $q=3.73\times 10^{-2}$）。
4. **Q4（迁移理论匹配度）：为什么新版跨细胞系迁移中 `RPE1-Ess` 收益高于 `Jurkat-Ess` 和 `HepG2-Ess`？**
   - **回复口径**：一旦将源/目标算子严格按**共同基因符号对齐并做在线尺度校准**（修复此前特征行不对齐导致的跨实验尺度混叠），共享基因归一化重布线距离给出严格单调排序：`RPE1-Ess`（$\Delta_{\mathrm{rew}}=1.002$，余弦 `0.498`）$<$ `Jurkat-Ess`（`1.158`，`0.330`）$<$ `HepG2-Ess`（`1.225`，`0.249`），冷启动第 1 轮收益随之精确单调排序（`+16.6%` $>$ `+11.3%` $>$ `-2.7%`），并与 Theorem 4 界定量吻合。
5. **Q5（潜混淆与弱工具抗扰）：若存在未测潜混淆或强共线性弱工具，4 折 2SLS 为什么不会放大循环偏差或崩溃？**
   - **回复口径**：主稿新增 **Proposition 1** 从折外零泄露正交与岭阻尼上界给出形式化保证，并在 `src/run_theory_stress_check.py`（`results/dual_causal_theory_stress.json`，Fig. 6(d)）通过 10 种子真值已知受控循环 SCM 压力测试验证：`4-fold 2SLS` 相比混淆循环 OLS 将 $B^\star$ 相对误差稳定降低 `12.9%–20.3%`（$p=9.77\times 10^{-4}$）、在反事实 $\mathrm{do}(y_S=0)$ 干预上优于混淆 OLS 与无环 `DCD-FG`（$p \le 1.37\times 10^{-2}$），弱工具（$\kappa_{\mathrm{inst}}=0.10$）下将 $W^\star$ 误差比无正则 2SLS 降低 `-26.7%`（$p=9.77\times 10^{-4}$）。
