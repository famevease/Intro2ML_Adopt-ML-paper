# POSTER CONTENT DRAFT & THEORETICAL CRITIQUE (M3 + LAB 2 BRIDGE)
## Paper: *Few-Shot Class-Incremental Learning via Training-Free Prototype Calibration* (TEEN, NeurIPS 2023)

* **Target Deliverable:** Single-slide Portrait A2 Poster (`42.0 cm × 59.4 cm` / `16.54 in × 23.39 in`, `.pptx`, English)
* **W&B Public Project:** `https://wandb.ai/tghien/Intro2ML-Group05`
* **Lab 1 Anchor Runs:** Base `7p556r1c` | Incremental `mq51zgks` | Sensitivity Sweep `phq5eqnt`
* **Lab 2 Tag Convention:** `tags=["lab2", ...]` *(All `[TEMPLATE: ...]` / `[LAB2_RUN_ID_*]` items below are placeholders and MUST be replaced with real Lab 2 measurements and W&B Run IDs)*

---

## 0. POSTER HEADER & COMPACT CONTEXT BLOCK (TOP BANNER)

### On-Poster Copy (Ultra-Concise)
* **Title:** Critical Analysis & Empirical Stress Testing of TEEN (*NeurIPS 2023*)
* **Subtitle:** *Can Training-Free Prototype Calibration Survive Semantic Independence, Base-Class Encroachment, and Varying Shot Regimes?*
* **Team 05:** Tran Gia Hien (Lead Critique & Poster) · Nguyen Hoang Long (Lead Lab 2 Stress Testing) | Intro to Machine Learning
* **Method Snapshot (Paper Eq. 1, 4–7 + Cosine Classifier L2-Norm):**
  $$\mathbf{c}_n = \frac{1}{K}\sum_{j=1}^K \phi_\theta(\mathbf{x}_j), \qquad S_{b,n} = \frac{\mathbf{c}_b \cdot \mathbf{c}_n}{\|\mathbf{c}_b\|_2 \|\mathbf{c}_n\|_2}\tau, \qquad w_{b,n} = \frac{e^{S_{b,n}}}{\sum_{i=0}^{B-1} e^{S_{i,n}}}, \qquad \bar{\mathbf{c}}_n = \mathcal{N}\!\left((1-\alpha)\mathbf{c}_n + \alpha\sum_{b=0}^{B-1} w_{b,n}\mathbf{c}_b\right)$$
  *(Note: Paper Eq. (4) defines $\bar{\mathbf{c}}_n = (1-\alpha)\mathbf{c}_n + \alpha\Delta\mathbf{c}_n$ and Eq. (7) substitutes $\Delta\mathbf{c}_n = \sum w_{b,n}\mathbf{c}_b$; L2 normalization $\mathcal{N}(\mathbf{v}) = \mathbf{v}/\|\mathbf{v}\|_2$ is applied for the Cosine Classifier in `src/calibration.py` & `src/models.py`; $\alpha \in [0,1]$, $\tau > 0$.)*
* **Diagnostic Metrics Verified from Paper (Eq. 2–3, Sec. 4.1):**
  $$\text{FNR} = \frac{\text{FN}}{\text{TP}+\text{FN}}\times 100\%, \quad \text{FPR} = \frac{\text{FP}}{\text{FP}+\text{TN}}\times 100\% \qquad \text{(Base = positive, New = negative)}$$
  $$\text{TBR} = \frac{M_b}{N_n}\times 100\%, \quad \text{TNR} = \frac{M_n}{N_b}\times 100\% \qquad \text{(Top-10 similar base; top-}\lfloor 20\%\times C_i\rfloor\text{ similar new)}$$

---

## 1. THREE VERIFIED STRENGTHS (GROUNDED IN READING & LAB 1)

> *Guideline check (`4-critique.md`): At least 3 strengths, each backed by concrete evidence from paper reading or Lab 1 reproduction rather than unsupported praise.*

### Strength 1: Catastrophic Forgetting Elimination via Representation Invariance
* **Poster Copy (35–45 words):**
  * **Claim:** Permanently freezing $\phi_\theta$ after Session 0 locks historical feature geometry ($\nabla_\theta = \mathbf{0}$), preventing parameter overwrite during few-shot updates.
  * **Evidence (Lab 1 Run `mq51zgks`):** Across 8 incremental 5-way 5-shot sessions on CIFAR-100, `BAcc` drops by only **`3.52 pp`** (`70.67% → 67.15%`), matching the official repo's `PD` trajectory (`25.60%` vs. `25.52%` on Colab L4).
* **Oral Defense Depth:**
  * Unlike replay/distillation (iCaRL) or bi-level GNN adaptation (TOPIC, CEC), zero gradient updates guarantee invariant base embeddings without storing a single historical raw image.

### Strength 2: Training-Free Closed-Form Adaptation with Negligible Incremental Cost
* **Poster Copy (35–45 words):**
  * **Claim:** Incremental adaptation reduces to deterministic cosine-weighted shrinkage ($\mathcal{O}(B \cdot d)$ vector ops per novel class, zero backpropagation).
  * **Evidence (Reading + Lab 1 Run `mq51zgks`):** All 8 incremental sessions (40 novel classes) execute in **`~17 s`** end-to-end on Colab GPU (`<2 ms` vector calibration per session), storing only $d=64$ floats per class (`<26 KB` for 100 classes).
* **Oral Defense Depth:**
  * In the paper's `complexity story`, incremental training parameter cost is $\mathcal{O}(1)$. However, as critiqued below, this ignores the heavy upfront pre-training budget in Session 0 (`600` epochs + `AutoAugment` uncovered in Lab 1).

### Strength 3: Principled Few-Shot Variance Reduction under Shared Semantic Priors
* **Poster Copy (35–45 words):**
  * **Claim:** When base and novel classes share visual attributes, convex shrinkage toward softmax-weighted base anchors mitigates 5-shot sampling variance ($\text{Cov}(\mathbf{c}_n) = \frac{1}{5}\boldsymbol{\Sigma}_n$).
  * **Evidence (Lab 1 Sweep `phq5eqnt`):** On CIFAR-100 at $\tau=16.0$, calibration lifts Session 8 `NAcc` from **`11.40%` ($\alpha=0.0$) → `14.68%` ($\alpha=0.7$)** (`+3.28 pp`) and `HMean` from **`19.50%` → `23.81%`** (`+4.31 pp`).
* **Oral Defense Depth:**
  * Consistent with James-Stein shrinkage ($d \ge 3$) and paper Table 4 (`miniImageNet`: `+10.3` to `+18.4 pp` `NAcc` over runner-up in Sessions 1–6) & Table 8 (`37.11% HMean`, `25.13% NAcc` at Session 8; note the PDF's Table 8 caption repeats "miniImageNet" as a typo while Table 4 already covers miniImageNet) — *provided* the base manifold supplies relevant directional anchors.

---

## 2. TWO CORE THEORETICAL LIMITATIONS (M3) & 1:1 LAB 2 PAIRING

> *Guideline check (`4-critique.md`): Scrutinize hidden assumptions, rigor of claims/proofs, problem & objective formulation, and complexity/generality. Each limitation must be theoretical, rigorously argued, and stated sharply enough to motivate a dedicated Lab 2 experiment.*

---

### LIMITATION 1: Unbounded Semantic Overlap Assumption & Softmax Sum-to-One Forcing

#### A. Poster Copy (Left Column of Pair 1 — Concise & Visual)
* **Core Flaw:** TEEN assumes every unseen class lies inside the **convex hull of base prototypes** ($\mathbf{c}_n \approx \Delta\mathbf{c}_n = \sum_{b=0}^{B-1} w_{b,n}\mathbf{c}_b$).
* **Mathematical Mechanism of Failure:**
  1. **Forced Probability Simplex (Eq. 6):** Because $\sum_{b=0}^{B-1} w_{b,n} = 1$ unconditionally, Softmax *cannot output zero weights* even when all cosine similarities $\cos(\mathbf{c}_b, \mathbf{c}_n) \le 0$ or near zero (semantically orthogonal / OOD classes).
  2. **Hyperspherical Distortion after L2 Normalization:** When $\mathbf{c}_n \perp \Delta\mathbf{c}_n$ or similarities flatten ($w_{b,n} \approx 1/B$), $\Delta\mathbf{c}_n$ collapses toward the base centroid with small norm $\|\Delta\mathbf{c}_n\|_2 \ll 1$, yet post-calibration normalization $\mathcal{N}(\bar{\mathbf{c}}_n)$ still drags $\bar{\mathbf{c}}_n$ toward unrelated base clusters.
  3. **Absence of Formal Guarantees:** The paper contains **zero theorems, lemmas, or convergence bounds**—relying solely on intuitive claims (Sec. 5.2) and same-domain benchmarks (acknowledged briefly in Sec. 7 *Limitations*). *(In our equations and code, we use the corrected summation $\sum_{b=0}^{B-1} w_{b,n}\mathbf{c}_b$ consistent with Eq. 6, fixing the paper's $b=1$ indexing typo in Eq. 7.)*
* **Falsifiable Prediction (→ Lab 2 Exp 1A & 1B):** As semantic overlap $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$ decreases or shifts OOD, TEEN ($\alpha > 0$) will **underperform uncalibrated NCM ($\alpha = 0.0$)** (*negative calibration*).

#### B. Deep M3 Theoretical Critique Notes (For Oral Defense & Poster Synthesis)
* **Hidden Assumption Exposed:** The authors claim the frozen encoder is an *"off-the-shelf semantic bridge"* (Sec. 1 & App. A.1). This only holds when novel classes recombine visual primitives already separated during supervised Cross-Entropy training on $D_0$. Under domain shift (e.g., street digits, medical scans, textures), $\phi_\theta$ maps novel samples to arbitrary low-margin regions where cosine similarity reflects low-level clutter rather than semantics.
* **Objective Mismatch:** Eq. (4)–(7) has **no rejection threshold or similarity gate**; it treats a high-similarity class (e.g., `[TEMPLATE ILLUSTRATIVE: s_n^max = 0.85]`) identically to a low-similarity/OOD class (e.g., `[TEMPLATE ILLUSTRATIVE: s_n^max = 0.12]`) *(replace these illustrative values with actual min/max $s_n^{\max}$ measured in Exp 1A/1B)*.
* **Link to Lab 2 (`src/stress_test_ood.py`, `tags=["lab2", "ood"]`):**
  * **Exp 1A (Cross-Domain OOD):** Base Session = CIFAR-100 (`7p556r1c`, 60 object classes); Incremental Sessions = **SVHN** (10 street-digit classes, native $32\times 32$ RGB, 5-shot). Measure `NAcc`, `AvgAcc`, and `HMean` across $\alpha \in \{0.0, 0.1, 0.3, 0.5, 0.7, 0.9\}$ (`[TEMPLATE: LAB2_RUN_ID_1A]`).
  * **Exp 1B (Controlled Semantic-Distance Split on CIFAR-100):** Partition the 40 incremental CIFAR-100 classes into quartiles by $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$ and plot calibration gain $\Delta\text{NAcc}(\alpha) = \text{NAcc}(\alpha) - \text{NAcc}(0)$ vs. semantic similarity (`[TEMPLATE: LAB2_RUN_ID_1B]`).

---

### LIMITATION 2: The Base–New Boundary Trade-off Paradox & Shot-Count Blindness

#### A. Poster Copy (Left Column of Pair 2 — Concise & Visual)
* **Core Flaw 1 — Geometric Paradox (Sec. 4.1 vs. Sec. 5.2):**
  * Sec. 4.1 diagnoses that novel instances are misclassified *into their most similar base classes* (high `TBR` / `FPR`).
  * Yet Eq. (7) **pulls** novel prototypes *closer* toward those exact similar base anchors ($\Delta\mathbf{c}_n \approx \mathbf{c}_n^{\text{base}}$) without proving any decision-boundary margin theorem.
  * **Consequence:** Calibration does not create "free" separability—it **trades Base Accuracy (`R→W` on Base) for Novel Accuracy (`W→R` on New)**. Even in the paper's own Table 1 (CIFAR-100 S8), `FNR` jumps from `13.78%` (ProtoNet) to **`18.75%`** (TEEN), and Fig. 3b shows `R→W` errors concentrate heavily on Base classes (`76.92%` in S1).
* **Core Flaw 2 — Shot-Count Blindness & Pre-training Dependence:**
  * Global constant $\alpha$ ($\alpha=0.1$ on CIFAR-100; $\alpha=0.5$ on miniImageNet/CUB-200) ignores sample size $K$: as $K$ grows, raw estimator variance $\text{Cov}(\mathbf{c}_n) = \frac{1}{K}\boldsymbol{\Sigma}_n$ shrinks, so fixed $\alpha > 0$ injects **unnecessary shrinkage bias** toward base priors.
  * Moreover, Lab 1 proved TEEN's "training-free" `NAcc` heavily depends on undisclosed Session 0 budgets (`600` epochs + `AutoAugment` vs. `100` epochs: `22.40%` vs. `11.95%` S8 `NAcc`), yet `AvgAcc` headline tables mask `BAcc` vs. `NAcc` asymmetry. *(For SimTEEN in Sec. 6.3, the mathematically consistent form is $\bar{\mathbf{c}}_n = (1-\alpha)\mathbf{c}_n + \frac{\alpha}{K}\sum_{k=1}^K \mathbf{c}_k$, correcting the paper's $\alpha / (1-\alpha)$ inversion and missing $1/K$ factor.)*
* **Falsifiable Predictions (→ Lab 2 Exp 2A & 2B):**
  1. Sweeping $\alpha \in [0, 0.9]$ will reveal a monotonic rise in **Base `R→W` / `FNR`** offsetting Novel `W→R` gains.
  2. Sweeping shot count **$K \in \{1, 3, 5, 10, 20, 50\}$** will expose a crossover point where fixed $\alpha > 0$ degrades accuracy below uncalibrated NCM ($\alpha = 0.0$).

#### B. Deep M3 Theoretical Critique Notes (For Oral Defense & Poster Synthesis)
* **Why Pulling Closer Can Hurt Base Classes:** In Cosine space, pulling $\mathbf{c}_n$ along the geodesic toward $\mathbf{c}_b^*$ shrinks the angular margin $\angle(\mathbf{c}_b^*, \bar{\mathbf{c}}_n)$. Test samples lying on the far side of $\mathbf{c}_n$ (away from $\mathbf{c}_b^*$) may become harder, while base boundary samples of class $b^*$ fall closer to $\bar{\mathbf{c}}_n$, driving `R→W` flips on base classes.
* **Why Constant $\alpha$ Violates Bias-Variance Optimality:** Under James-Stein shrinkage, optimal shrinkage intensity scales inversely with sample count ($\propto \frac{\sigma^2 / K}{\|\mu_n - \Delta c_n\|^2}$). Fixing $\alpha$ across all $K$ and all base-separability regimes violates this principle.
* **Complexity & Generality Limits:** While incremental calibration is $\mathcal{O}(1)$ in backpropagation, prototype matching still scales as $\mathcal{O}(B \cdot d)$ per novel class and $\mathcal{O}((B + \sum C_i)\cdot d)$ at inference, and all empirical validation in the paper is restricted to same-domain, fixed $K=5$-shot benchmarks.
* **Link to Lab 2 (`src/analyze_tradeoff_shots.py` & `src/adaptive_calibration.py`, `tags=["lab2", ...]`):**
  * **Exp 2A (Confusion & Transition Anatomy):** Compute paper Eq. (2)–(3) (`FNR`, `FPR`, `TBR`, `TNR`) and transition ratios (`UC`, `W→R`, `R→W`) across $\alpha \in [0.0, 0.9]$ on CIFAR-100 (`[TEMPLATE: LAB2_RUN_ID_2A]`).
  * **Exp 2B ($K$-Shot Sensitivity Sweep):** Evaluate $K \in \{1, 3, 5, 10, 20, 50\}$ comparing $\alpha = 0.0$ vs. $\alpha \in \{0.1, 0.5, 0.7\}$ (`[TEMPLATE: LAB2_RUN_ID_2B]`).
  * **Exp 2C (Replacement Baseline — Similarity-Gated Adaptive $\alpha_n$):** Test a simple non-parametric fix on both CIFAR-100 and SVHN OOD (`[TEMPLATE: LAB2_RUN_ID_2C]`).

---

## 3. TWO FUTURE DIRECTIONS (DERIVED DIRECTLY FROM CRITIQUE)

> *Guideline check (`4-critique.md`): At least 2 future directions, directly motivated by the limitations uncovered in the critique.*

### Direction 1: Similarity-Gated & Sample-Aware Adaptive Calibration ($\alpha_n$)
* **Poster Copy (Concise + Formula):**
  * **Motivation:** Replace TEEN's blind global $\alpha$ with a closed-form, class-specific shrinkage coefficient $\alpha_n$ modulated by (i) **semantic confidence** $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$ (or normalized weight entropy $1 - H(\mathbf{w}_n)/\log B$) and (ii) **support sample count** $K_n$ *(proposed template formula — finalize exact gating form/threshold $\gamma$ after Exp 2C)*:
    $$\alpha_n = \alpha_0 \cdot \text{clip}\!\left(\frac{s_n^{\max} - \gamma}{1 - \gamma},\, 0,\, 1\right) \cdot \min\!\left(1,\, \sqrt{\frac{5}{K_n}}\right)$$
  * **Expected Effect & Preliminary Validation (Lab 2 Exp 2C):** Automatically gates $\alpha_n \to 0$ on OOD/orthogonal classes (eliminating negative transfer on SVHN) and decays shrinkage as $K_n$ increases, while preserving TEEN's gains on same-domain 5-shot tasks (`[TEMPLATE: LAB2_RUN_ID_2C + measured numbers]`).

### Direction 2: Margin-Preserving & Inter-Session Prototype Calibration
* **Poster Copy (Concise):**
  * **Motivation:** Address Base `R→W` encroachment (Limitation 2) and inter-session blindness by two targeted extensions:
    1. **Angular-Margin Constrained Update:** Project or bound $\bar{\mathbf{c}}_n$ such that $\cos(\bar{\mathbf{c}}_n, \mathbf{c}_b^*) \le \cos(\mathbf{c}_n, \mathbf{c}_b^*) + \delta_{\text{margin}}$ (or calibrate only along components orthogonal to nearest base confusion hyperplanes), capping base `FNR` spikes.
    2. **Progressive Anchor Pool:** After Session $i$, allow high-confidence or high-shot calibrated novel prototypes from $\mathcal{C}_1 \dots \mathcal{C}_{i-1}$ to enter the reference anchor set alongside Base classes, improving calibration when later incremental classes relate more closely to recent tasks than to Session 0.

---

## 4. SUGGESTED A2 PORTRAIT POSTER LAYOUT (1 SLIDE, ENGLISH)

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ [HEADER]  CRITICAL ANALYSIS & EMPIRICAL STRESS TESTING OF TEEN (NeurIPS'23) │
│           Team 05: Tran Gia Hien & Nguyen Hoang Long | GitHub + W&B QR      │
├─────────────────────────────────────────────────────────────────────────────┤
│ [ROW 1: METHOD SNAPSHOT & 3 VERIFIED STRENGTHS (from Reading + Lab 1)]      │
│  • Method Eq. (1, 5–7) Mini-Diagram                                         │
│  • Strength 1: Zero Forgetting (mq51zgks: BAcc -3.52 pp over 8 sessions)    │
│  • Strength 2: Training-Free Speed (~17s total; <26 KB prototype bank)      │
│  • Strength 3: Same-Domain Gain (phq5eqnt: NAcc +3.28 pp, HMean +4.31 pp)   │
├──────────────────────────────────────┬──────────────────────────────────────┤
│ [PAIR 1 — LEFT: M3 LIMITATION 1]     │ [PAIR 1 — RIGHT: LAB 2 EMPIRICS]     │
│ Semantic Overlap & Sum-to-One        │ Exp 1A: SVHN Cross-Domain OOD Plot   │
│ Softmax Forcing (No OOD Rejection)   │ Exp 1B: CIFAR-100 Sim-Quartile Plot  │
│ + Self-drawn 2D Hypersphere Diagram  │ + W&B Run IDs [TEMPLATE: 1A, 1B]   │
├──────────────────────────────────────┼──────────────────────────────────────┤
│ [PAIR 2 — LEFT: M3 LIMITATION 2]     │ [PAIR 2 — RIGHT: LAB 2 EMPIRICS]     │
│ Base-New Paradox (R->W vs W->R) &    │ Exp 2A: FNR/FPR & R->W vs W->R Curve │
│ Shot-Count Blindness (Fixed alpha)   │ Exp 2B: K-Shot Crossover (K=1..50)   │
│ + Self-drawn Boundary Encroachment   │ + W&B Run IDs [TEMPLATE: 2A, 2B]   │
├──────────────────────────────────────┴──────────────────────────────────────┤
│ [BOTTOM ROW: 2 FUTURE DIRECTIONS + PRELIMINARY REPLACEMENT BASELINE]        │
│  • Dir 1: Similarity-Gated Adaptive alpha_n  | Exp 2C Table [TEMPLATE: 2C]  │
│  • Dir 2: Margin-Preserving & Inter-Session  | IEEE Footnote References     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. IEEE FOOTNOTE REFERENCES (FOR BOTTOM OF POSTER)

* `[1]` Q.-W. Wang, D.-W. Zhou, Y.-K. Zhang, D.-C. Zhan, and H.-J. Ye, "Few-Shot Class-Incremental Learning via Training-Free Prototype Calibration," in *NeurIPS*, 2023.
* `[2]` X. Tao, X. Hong, X. Chang, S. Dong, X. Wei, and Y. Gong, "Few-shot class-incremental learning," in *CVPR*, 2020.
* `[3]` J. Snell, K. Swersky, and R. Zemel, "Prototypical networks for few-shot learning," in *NIPS*, 2017.
* `[4]` W. James and C. Stein, "Estimation with quadratic loss," in *Proc. 4th Berkeley Symp. Math. Statist. Prob.*, vol. 1, 1961, pp. 361–379.
* `[5]` Y. Netzer et al., "Reading digits in natural images with unsupervised feature learning," in *NIPS Workshop on Deep Learning and Unsupervised Feature Learning*, 2011. *(SVHN OOD benchmark)*
