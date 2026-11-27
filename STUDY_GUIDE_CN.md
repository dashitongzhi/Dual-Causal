# Paper 8 中文精读与答辩指南：`Dual-Causal`

> **主稿标题**：*Closed-Loop Dual Control for Online Causal Discovery and Optimal Perturbation Intervention*（14 页 IEEEtran Regular Paper）
> **开源仓库**：[`https://github.com/dashitongzhi/Dual-Causal`](https://github.com/dashitongzhi/Dual-Causal)
> **投递清单**：[`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md)
> **实测数据底座**：6 个真实人类 Perturb-seq 队列共 **$3{,}046{,}757$ 个单细胞**（`K562-Ess`, `RPE1-Ess`, `K562-GWPS`, `Norman-Combo`, `Jurkat-Ess`, `HepG2-Ess`），**10 个随机种子 $\times$ 8 个 Hallmark 靶向表达程序**（每队列 80 组独立闭环运行 + $\lambda_0$/$(T,B)$ 敏感性网格 + 独占 `0%`-idle A100 扩展测时），全程 **NVIDIA A100-SXM4-80GB GPU（TF32 加速）** 实测，**零目标表达泄露**。

---

## 一、 研究动机：为什么主动基因扰动筛查本质上是“对偶控制”？

在单细胞 CRISPR 筛查中，假设我们拥有 $N \approx 10^4$ 个候选基因扰动库（单基因或双基因组合），目标是在有限实验预算 $T$ 轮（每轮选批大小 $B$）内同步完成两件事：
1. **生物控制目标（Exploitation / Steering）**：尽快找到能把细胞转录组差分化状态 $y_i \in \mathbb{R}^d$ 推向期望靶点 $y^\star$ 的调控因子；
2. **因果辨识目标（Exploration / System Identification）**：精准估计全局因果响应算子 $\Theta = (I_d - W)^{-1} B$，理解网络结构并泛化到未测候选。

传统范式在三处“分离”上失效：
- **开环深度预测器不驱动实验**：以 `GEARS` / `CPA` / `scGPT` 为代表的被动深度模型在仅有几百个观测扰动时极易小样本过拟合、区间覆盖欠校准（`GEARS` 仅 `0.823–0.837`），且在稀疏全基因组空间缺乏高杠杆选样策略；
- **纯实验设计与纯贪婪控制的对立**：`Pure-EIG`（纯粹最大化后验对数行列式信息增益）只挑先验杠杆最大的边缘基因，在 `K562-GWPS`（9,866 基因）上 `Top-10 Recall = 0.000`；`Greedy-Exploit` 只做盲目利用而在样本外因果预测 Pearson $R$ 上明显落后；
- **忽略稳态反馈环与端到端内生性**：基因网络普遍存在稳态正/负反馈环（Cyclic SCM: $y = Wy + B\phi + \varepsilon$），强迫无环的 DAG 算法（如 `DCD-FG`）会破坏稳态平衡结构，而在观测 $y$ 上直接回归又会产生联立内生性偏误。

**Dual-Causal 的核心思想**源自经典控制论中的 **Fel'dbaum 对偶控制（Dual Control, 1960）**——在植物参数未知时，控制输入 $S_t$ 既要承担“推动系统逼近目标”的作用（Control），又必须承担“主动探测未知模态以压缩未来辨识误差”的作用（Probing）。

---

## 二、 核心方法与逐公式精读

### 1. 严格零泄露 Enrichr 生物先验 + 双尺度正交 RFF（`src/data_loader.py` & `dual_causal.py`）
在接触任何表达矩阵 $Y$ 前，仅从 5 个外部数据库（Hallmark, KEGG, CORUM, Reactome, GO_BP 共 8,950 个功能集）构造 28 维 SVD 正交通路基并拼接 4 维对数度特征（$r_{\mathrm{base}}=32$），覆盖 6 大队列 `90.0%–94.2%` 扰动；再叠加 $r_{\mathrm{rff}}=24$ 维**双尺度 QR 正交**确定性中心化 RFF（$\gamma_{\mathrm{low}}=0.80, \gamma_{\mathrm{high}}=1.55$，总维数 $r=56$）：
$$\psi(\phi^{\mathrm{base}}) = \frac{0.55}{\sqrt{r_{\mathrm{rff}}}}\big(\cos(\Omega^\top \phi^{\mathrm{base}} + b) - \cos(b)\big)$$
减去 $\cos(b)$ 保证 $\psi(0)=0$（零扰动即零响应），配合分块先验 $V_0 = \mathrm{diag}(p_{\mathrm{lin}} I_{32},\, p_{\mathrm{rff}} I_{24})$ 与 $n_t \ge 32$ 时的闭式 **LOO-GCV** 调参，避免非线性分支在小样本过拟合。

### 2. 低秩循环 SCM 与 4 折交叉拟合 2SLS
将闭环反馈约束到已观测响应 $D_t$ 张成的前 $k \le 12$ 维主调控模块子空间 $P_k \in \mathbb{R}^{d \times k}$ ($P_k^\top P_k = I_k$)：
$$W_t = P_k M_t P_k^\top,\qquad \mathrm{diag}(M_t) = 0,\qquad \|M_t\|_2 \le \rho_{\max} = 0.72 < 1$$
通过交错 4 折交叉拟合 2SLS（在 $2.5 V_0^{\mathrm{eff}}$ 强先验下求折外直连工具预测 $Z_{\mathrm{oof}}$，剔除残差内生性后对 $(U_k, R_k)$ 做岭回归并奇异值裁剪到 $\rho_{\max}=0.72$），再对候选增益 $\alpha_w \in \{0.0, 0.20, 0.45, 0.75\}$ 执行严格折外 SSE 安全门控（只在泛化提升至少 `0.02%` 时激活，实测 $\alpha_w \le 0.750$、$\rho(M_t) \le 0.540 < 0.72$）。

### 3. Kronecker–Sylvester 耦合 MAP、各向异性经验贝叶斯收缩与 Woodbury 预解式
直接将无环最小二乘 $\hat{\Theta}_0$ 乘 $(I_d-W_t)$ 当作 $B$ 再乘回 $(I_d-W_t)^{-1}$ 会在代数上精确抵消回 $\hat{\Theta}_0$！**Dual-Causal** 改为直接对全响应 $\Theta$ 求解耦合 Sylvester 极小化问题（Eqs. 5–7）：
$$\Theta G_t + (I_d - W_t)^\top(I_d - W_t)\Theta V_0^{\mathrm{eff}} = \sigma^{-2} Y_{\mathcal{O}_t}^\top \Phi_{\mathcal{O}_t} + (I_d - W_t)^\top B_0^{\mathrm{eff}} V_0^{\mathrm{eff}}$$
对 $(G_t, V_0^{\mathrm{eff}})$ 做广义特征分解并与模块基 $(I_k-\hat{M}_t)^\top(I_k-\hat{M}_t)$ 对角化，以 $O(kr(d+k))$ 复杂度解出精确 $\hat{\Theta}_{\mathrm{raw}}$ 和 $\hat{B}_{\mathrm{raw}}=(I_d-W_t)\hat{\Theta}_{\mathrm{raw}}$。随后对 $B_{\mathrm{raw}}$ 逐元素实施各向异性后验-$t$ 经验贝叶斯收缩（$c_{\mathrm{lin}}=0.18$, $c_{\mathrm{rff}}=0.55$, 下界 $0.55$）得 $\tilde{B}_t$，结合顺式靶向残差脉冲传播与 $k \times k$ **Woodbury 预解式**（Eq. 8）：
$$(I_d - W_t)^{-1} = I_d + P_k\big((I_k - \hat{M}_t)^{-1} - I_k\big)P_k^\top$$
并通过微小矩阵 (`<=192x192`) **CPU LAPACK 卸载**与 Tensor Core 大矩阵乘协同，彻底规避了小矩阵 CUDA kernel 发射抖动。

### 4. 尺度不变方向效用、秩-1 次模批选择与基因对齐迁移
定义自适应平滑方向效用 $J(y; y^\star) = \langle y, \hat{e}^\star\rangle / \sqrt{\|y\|_2^2 + c_{0,t}^2} \in (-1, 1)$（防止高毒性离群暴走）与非负 UCB 控制分 $u_{\mathrm{ctrl}}(i) \ge 0$，贪婪最大化：
$$F_t(S) = \sum_{i \in S} u_{\mathrm{ctrl}}(i) + \lambda_t \cdot \frac{1}{2}\ln\det\!\left(I_r + \sigma_{\mathrm{eig}}^{-2} V_t^{-1}\sum_{i \in S}\phi_i \phi_i^\top\right)$$
其中 $\lambda_t = \min(\lambda_{t-1}, \lambda_0(\mathrm{tr}(V_t^{-1})/\mathrm{tr}(V_0^{-1}))^{0.18})$（$\lambda_0 = 0.48$），批内 Sherman–Morrison 更新把复杂度降至 $O(BNr + Br^2)$。跨细胞系迁移中，先按大写的 HGNC 基因名将 $(\Theta_{\mathrm{src}}, V_{\mathrm{src}}, \mathcal{G}_{\mathrm{src}})$ 与目标读出面板对齐、Round-0 中位范数匹配并在线拟合非负测定增益 $\hat{\beta}_{\mathrm{tr}}$，彻底消除了跨实验量纲混叠。

---

## 三、 理论证明体系总览（1 个命题 + 4 大定理 + 1 条注记，详见 Appendix A）

| 结论 | 核心内容与技术工具 | 物理/控制含义 |
|---|---|---|
| **Proposition 1** | 交错 4 折交叉拟合 2SLS 在零泄露先验下满足条件正交 $\mathbb{E}[U_{k,i}^\top \varepsilon_i \mid D_t \setminus D_{t,f(i)}, P_k]=0$（至 $O_p(n_t^{-1/2})$），消除循环 OLS 联立偏误；弱工具时岭阻尼 $\gamma_t$ 界定 $\|\hat{M}_t\|_2 \le (2\sqrt{\gamma_t})^{-1}\|R_k\|_2$ 防止方差爆炸 | 严格解释为什么在存在未测潜混淆 $\Xi$ 与弱工具条件下，2SLS 仍能稳定估计闭环反馈并保持预解式良态 |
| **Theorem 1** | $\|(I_d - W_t)^{-1}\|_2 \le (1-\rho_{\max})^{-1}$；$\mathrm{tr}(V_t^{-1}) \le r/(p_0 + c_1 tB)$，$\lambda_t = O(t^{-0.18})$；用特征基 $U_d$ 与广义特征向量 $S_r$（**无需可交换假设**）与 AM--GM 界定后验-$t$ EB 收缩漂移，得算子误差 $O(\frac{\sigma_0}{(1-\rho_{\max})^2\sqrt{\lambda_{\min}(V_t)}}\sqrt{rd+d\ln\frac{d}{\delta}})$ + Cross-fitting $O_p((1-\rho_{\max})^{-2}(tB)^{-1/2})$ | 谱约束保证循环反馈有界稳定；算子辨识误差按 $O(t^{-1/2})$ 严格收敛 |
| **Theorem 2** | $u_{\mathrm{ctrl}} \ge 0$ 与高斯互信息单调次模性（“Information never hurts”）+ Nemhauser–Wolsey $F_t(S_t) \ge (1 - e^{-1}) F_t(S^\star)$；复杂性降至 $O(BNr + Br^2)$ | 单批 $B$ 个候选去重且高效覆盖全局最优批的 $63.2\%$ 以上 |
| **Theorem 3** | 通过剩余候选池 $\mathcal{U}_t$ 与无放回前 $TB$ 集合 $S_{\mathrm{top}}$ 鸽巢双射 + $\mathrm{tr}(A^{-1}(A-B)) \le \ln\det(AB^{-1})$ 得出 $V_t^{-1} \preceq \kappa_B V_{t+1}^{-1}$ 批内 Elliptical Potential 引理，证明 $\max(R_T, R_T^{\mathrm{nr}}) = O(\frac{1}{c_0}\sqrt{\kappa_B rdBT\ln T} + \lambda_0 \kappa_B r \ln(TB)) = \tilde{O}(\sqrt{T})$ | 同时刻画单轮最优与全局无放回最优方向后悔的 $\tilde{O}(\sqrt{T})$ 次线性收敛 |
| **Remark 1** | 证明有限池经验静态天花板后悔 $R_T^{\mathrm{static}}$ 与全局无放回后悔 $R_T^{\mathrm{nr}}$ 之差等于与策略无关常数 $\sum_{m=1}^{TB}(J_{(1)}^\star - J_{(m)}^\star)$ | 解释为什么实验表中成对排序恒等、而每查询后悔 $R_T^{\mathrm{nr}}/(TB)$ 随 $T$ 严格下降 |
| **Theorem 4** | 跨细胞系经验贝叶斯偏差–方差分解（Eq. 19）：方差随 $(V_t^{\mathrm{tr}})^{-1} \preceq V_t^{-1}$ 严格收缩，偏差项受共享基因重布线距离 $\Delta_{\mathrm{rew}}^2 = \|\bar{\Theta}_{\mathrm{tgt}} - \bar{\Theta}_{\mathrm{src}}\|_F^2$ 控制 | 重布线越小冷启动越强；重布线过大时由 $\kappa_t = O(t^{-2})$ 与 $\hat{\beta}_{\mathrm{tr}}$ 自动衰减退火 |

---

## 四、 最新 NVIDIA A100 与受控循环 SCM 压力测试结论

1. **6 队列主基准**：
   - **`K562-GWPS` (1,989,649 细胞, $N=9{,}866$)**: **包揽三项核心第一**——Best Cosine **`0.306 ± 0.074`**、Top-10 Recall **`0.160`**、最低后悔 **`123.88 ± 35.58`**（相对 Random `136.71` 降 **`9.39%`**），对全部 7 个基线 BH-FDR **$q \le 1.44\times 10^{-4}$**（vs Random/Pure-EIG `2.81e-14`、GEARS `8.49e-9`、Greedy `4.59e-7`、DCD-FG `2.09e-6`、CPA/scGPT `1.44e-4`）。
   - **`HepG2-Ess` (144,619 细胞, $N=2{,}393$)**: 再度包揽 **Best Cosine `0.256`、Top-10 Recall `0.233`（领先第二名 scGPT `0.144` 高达 `+61.8%`）、最低后悔 `50.41 ± 14.85`（降幅 `14.19%`）**，对全部 7 个基线 **$q \le 4.22\times 10^{-4}$**，且样本外 $R=0.379$ 横扫全部 5 个非随机基线（$q \le 1.46\times 10^{-10}$）。
   - **帕累托领先与必需基因筛查**：跨 6 队列平均后悔降幅 **`7.98%`** 位居全部 8 方法第 1；在 `K562-Ess`（Cos `0.282`, Recall `0.211`, $R=0.249$）与 `Jurkat-Ess`（Cos `0.256`, Recall `0.096`, $R=0.172$）占据 Best Cos、Recall 与因果预测第一及后悔次席（`55.07`/`58.89` vs CPA `54.55`/`58.15`）；95% 区间覆盖保持在 **`0.950–0.981`**。
2. **消融、凸 U 型敏感性与基因对齐迁移**：
   - 去掉 EIG 或次模多样性均引起统计显著后悔恶化（$q \le 2.17\times 10^{-2}$ / $3.76\times 10^{-7}$）；$\lambda_0 \in \{0.00, 0.12, 0.28, 0.48, 0.68, 0.90\}$ 在 `K562-GWPS`（`130.14 -> 124.62 -> 124.19 -> 123.88 -> 124.19 -> 125.01`）与 `RPE1-Ess`（`62.87 -> 62.44 -> 62.13 -> 62.04 -> 62.53 -> 62.78`）呈现以默认 **`0.48` 为精确最小值的凸 U 型前沿**（Fig. 4(c) / Fig. 7(c)）。
   - 跨细胞系迁移呈现完美 Theorem 4 单调性：`RPE1-Ess`（$\Delta_{\mathrm{rew}}=1.002 \to$ Rd-1 **`+16.6%`**, Top-10 **`+50.9%`** `0.116->0.175`, regret `62.04->61.64`）$>$ `Jurkat-Ess`（`1.158 \to` Rd-1 **`+11.3%`**, regret `58.89->58.64`）$>$ `HepG2-Ess`（`1.225 \to` $R$ `0.379->0.390`, drag 仅 `+0.33`）。
3. **受控循环 SCM 压力验证（`src/run_theory_stress_check.py`, 10 种子 CPU, Fig. 6(d)）**：
   - 在已知真值 $(W^\star, B^\star)$ 与未测潜混淆 $\sigma_\xi \in [0.25, 1.00]$ 下，4 折交叉拟合 2SLS 将直连因果矩阵相对误差 $\|\hat{B}_T - B^\star\|_F/\|B^\star\|_F$ 较混淆 OLS 降低 **`12.9%–20.3%`**（如 $\sigma_\xi=0.25$: `0.556 vs. 0.698`, $p=9.77\times 10^{-4}$），且在反事实顶Hub夹持 $\mathrm{do}(y_S=0)$ 误差上同步优于混淆 OLS（$p \le 1.37\times 10^{-2}$ for $\sigma_\xi \le 0.75$）与无环 `DCD-FG`（全 $\sigma_\xi$, $p \le 1.37\times 10^{-2}$）。
   - 弱工具条件下（$\kappa_{\mathrm{inst}}=0.10, \sigma_\xi=0.35$），岭阻尼与折外门控使 $W_T$ 相对误差较无正则 2SLS 降低 **`-26.7%`**（$p=9.77\times 10^{-4}$）；随轮次从 $T=4 \to 24$（$B=8$），每查询无放回后悔 $R_T^{\mathrm{nr}}/(TB)$ 单调下降 **`-45.0%`**（`0.3011 -> 0.1655`）。
4. **独占 `0%`-idle A100 扩展性与无泄露生物发现**：$N=500 \to 9{,}866$ 单轮耗时稳定在 **`64.05 -> 57.49 -> 60.97 ms`**，峰值显存仅 **`47.32 MB`**（较 `scGPT-Adapter` 提速 **`4.03×`**、省显存 **`17.86×`**；较 `GEARS` 提速 **`3.00×`**、较 `CPA` 提速 **`1.62×`**）。无泄露精确重现 `RPL18A (0.585)`、`MCM6 (0.346)`、`XPO1 (0.351)`、`VPS28 (0.463)`、`XRCC5 (0.398)`、`PPIA (0.369)` 与 `FOXA1+HOXB9 (0.520 vs 0.523)`。

---

## 五、 投刊策略与高频审稿/答辩 Q&A

- **首冲目标**：*IEEE TPAMI*（14 页 `IEEEtran` 现有格式直接投稿）$\to$ 同档备用 *JMLR* $\to$ 交叉顶刊 *Nature Computational Science* $\to$ 稳妥控制双刊 *IEEE TCYB* / *TNNLS*（详见 [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md)）。
- **与 Paper 3 (`KGC-MPC`) 的核心区隔**：Paper 3 是**离线静态全观测基因表达上的给药剂量安全管 Koopman MPC**（研究连续轨线收敛），Paper 8 是**未知离散大池、零表达先验泄露下的闭环在线主动实验选批与因果发现**（研究“下一步去 wet-lab 测哪些基因”与对偶控制后悔），两者模型、数学定理、数据协议与基线完全正交。
