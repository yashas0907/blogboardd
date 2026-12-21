# Statistical Foundations of Fairness, Bias Detection, and Equity in Foundation Models  

*Published by the Statistics for AI Community*  

---

## Introduction  

Foundation models—large language, vision, and multimodal networks trained on massive, heterogeneous corpora—are increasingly deployed in high‑stakes settings such as hiring, lending, and criminal‑justice risk assessment. Their scale amplifies both **predictive performance** and **societal impact**, making rigorous statistical scrutiny of fairness essential.  

This tutorial presents a **complete statistical toolkit** for detecting, quantifying, and managing bias in foundation models. We cover:

1. **Hypothesis‑testing frameworks** for violations of **demographic parity** and **equalized odds**.  
2. **Bayesian hierarchical models** that capture uncertainty in fairness metrics across intersecting subpopulations.  
3. **Causal inference and counterfactual analysis** for attributing bias to data, model architecture, or training procedures.  
4. A **formal risk‑benefit analysis** that balances fairness constraints against utility loss and computational overhead.  

Each section blends theory with practical guidance, enabling practitioners to move from ad‑hoc audits to statistically sound fairness engineering.

---

## 1. Hypothesis‑Testing Frameworks for Demographic Parity and Equalized Odds Violations  

### 1.1 Core fairness definitions  

| Metric | Formal definition | Interpretation |
|--------|-------------------|----------------|
| **Demographic Parity (DP)** | \(\Pr(\hat{Y}=1 \mid A=a) = \Pr(\hat{Y}=1 \mid A=b)\) for all protected groups \(a,b\). | The model’s positive prediction rate is independent of the protected attribute \(A\). |
| **Equalized Odds (EO)** | \(\Pr(\hat{Y}=1 \mid Y=y, A=a) = \Pr(\hat{Y}=1 \mid Y=y, A=b)\) for each outcome class \(y\). | Conditional on the true label, prediction rates are equal across groups. |

*References: Hardt et al., 2016; Dwork et al., 2012.*

### 1.2 Classical testing approaches  

1. **Chi‑square test of independence**  
   - Construct a contingency table of \((\hat{Y}, A)\) (DP) or \((\hat{Y}, Y, A)\) (EO).  
   - Compute \(\chi^2 = \sum \frac{(O_{ijk} - E_{ijk})^2}{E_{ijk}}\) where \(O\) are observed counts and \(E\) expected under the null of parity.  
   - Degrees of freedom: \((|A|-1)\) for DP, \((|A|-1)\times|Y|\) for EO.  

2. **Permutation (randomization) test**  
   - Randomly permute the protected attribute \(A\) while keeping \((\hat{Y}, Y)\) fixed.  
   - Re‑compute the disparity metric (e.g., absolute DP gap) for each permutation to obtain an empirical null distribution.  
   - The *p*-value is the proportion of permutations with a metric ≥ the observed value.  

3. **Multiple‑testing correction**  
   - When evaluating many intersecting subgroups (race × gender × age), control the family‑wise error rate using Holm‑Bonferroni or the false discovery rate (Benjamini–Hochberg).  

### 1.3 Power considerations for large models  

- **Effect size**: Use the **Cohen’s *h*** for proportion differences, \(h = 2\arcsin\sqrt{p_1} - 2\arcsin\sqrt{p_2}\).  
- **Sample size**: For a target power \(1-\beta\) and significance \(\alpha\), the required number of instances per group is  
  \[
  n \approx \frac{(z_{1-\alpha/2}+z_{1-\beta})^2}{h^2}.
  \]  
- **Rare subpopulations**: Apply **exact tests** (Fisher’s exact) or **Bayesian** alternatives (see Section 2) to avoid inflated Type I error due to sparse cells.  

---

## 2. Bayesian Hierarchical Models for Quantifying Uncertainty in Fairness Metrics  

### 2.1 Why hierarchical modeling?  

Foundation models are often evaluated on **intersectional slices** (e.g., Black women aged 30‑40). Direct point estimates of DP or EO for such slices can be noisy or undefined when counts are low. Hierarchical Bayes provides **partial pooling**, borrowing strength across related groups while preserving group‑specific variation.

### 2.2 Model specification  

#### 2.2.1 Demographic parity (binomial likelihood)  

For group \(g\) (defined by a combination of protected attributes), let \(y_g\) be the number of positive predictions and \(n_g\) the total instances.  

\[
\begin{aligned}
y_g &\sim \text{Binomial}(n_g, \theta_g) \\
\text{logit}(\theta_g) &= \mu + \alpha_{a(g)} + \beta_{b(g)} + \dots \\
\mu &\sim \mathcal{N}(0, 5) \\
\alpha_{a} &\sim \mathcal{N}(0, \sigma_{\alpha}^2) \\
\beta_{b} &\sim \mathcal{N}(0, \sigma_{\beta}^2) \\
\sigma_{\alpha}, \sigma_{\beta} &\sim \text{Half‑Cauchy}(0, 2.5).
\end{aligned}
\]

- \(\alpha_{a(g)}\) captures the effect of protected attribute level \(a\) (e.g., gender).  
- Additional hierarchical levels can encode geographic or temporal nesting.

#### 2.2.2 Equalized odds (logistic regression with outcome conditioning)  

For each true label \(y\in\{0,1\}\),

\[
\begin{aligned}
y_{g,y} &\sim \text{Binomial}(n_{g,y}, \theta_{g,y}) \\
\text{logit}(\theta_{g,y}) &= \mu_y + \alpha_{a(g),y} + \beta_{b(g),y} + \dots
\end{aligned}
\]

Posterior samples of \(\theta_{g}\) (DP) or \(\theta_{g,y}\) (EO) yield **credible intervals** that directly quantify uncertainty.  

*Reference: Gelman et al., 2013 (Bayesian Data Analysis).*

### 2.3 Practical workflow  

1. **Data preparation** – Aggregate predictions by intersecting groups; retain counts \(y_g, n_g\).  
2. **Model fitting** – Use Hamiltonian Monte Carlo (e.g., Stan, PyMC) with at least 4 chains and 1 000 warm‑up iterations.  
3. **Posterior checks** – Verify calibration with posterior predictive checks; examine \(\hat{R}\) diagnostics.  
4. **Decision making** – Report **posterior probability** that a disparity exceeds a policy threshold (e.g., \(\Pr(|\theta_{g_1} - \theta_{g_2}| > \delta \mid \text{data})\)).  

Hierarchical posteriors also enable **simulation‑based sensitivity analysis**: vary hyper‑priors to assess robustness of fairness conclusions.

---

## 3. Causal Inference and Counterfactual Analysis for Attributing Bias Sources  

### 3.1 From correlation to causation  

Statistical parity metrics are **observational**; they do not reveal *why* a model behaves unfairly. Causal frameworks answer questions such as:

- Does the training data distribution cause the observed disparity?  
- Would removing a particular feature (e.g., ZIP code) reduce bias?  

*Key references: Pearl, 2009; Rosenbaum & Rubin, 1983.*

### 3.2 Structural causal model (SCM) for a classifier  

Consider variables:

- \(A\): protected attribute (e.g., race).  
- \(X\): observed covariates (education, income).  
- \(U\): latent confounders (unmeasured ability).  
- \(Y\): true label.  
- \(\hat{Y}=f_{\theta}(X, A)\): model prediction.

The SCM is defined by structural equations:

\[
\begin{aligned}
X &= g_X(A, U, \epsilon_X) \\
Y &= g_Y(X, A, U, \epsilon_Y) \\
\hat{Y} &= f_{\theta}(X, A).
\end{aligned}
\]

### 3.3 Counterfactual fairness  

*Kusner et al., 2017* define a predictor \(\hat{Y}\) as **counterfactually fair** if for any individual,

\[
\hat{Y}_{A \leftarrow a}(U) \;\stackrel{d}{=}\; \hat{Y}_{A \leftarrow a'}(U) \quad \forall a,a'.
\]

In practice, we:

1. **Learn the SCM** (e.g., using Bayesian networks or causal discovery algorithms).  
2. **Sample counterfactuals**: intervene on \(A\) while holding latent \(U\) fixed.  
3. **Estimate disparity** between \(\hat{Y}_{A=a}\) and \(\hat{Y}_{A=a'}\).  

If the counterfactual gap is negligible, the model’s unfairness is likely **spurious** (driven by statistical associations). A large gap signals **direct causal influence** of \(A\) on predictions.

### 3.4 Mediation analysis for bias attribution  

Decompose the total effect of \(A\) on \(\hat{Y}\) into:

- **Direct effect** (path \(A \rightarrow \hat{Y}\)).  
- **Indirect effect** through mediators \(X\) (e.g., education).  

Using **natural indirect effect** formulas (Imai et al., 2010), we can quantify how much of the disparity is explained by **feature leakage** versus **model architecture**. This informs mitigation strategies: feature removal, re‑weighting, or architecture redesign.

---

## 4. Formal Risk‑Benefit Analysis of Fairness Constraints  

### 4.1 Decision‑theoretic framing  

Let  

- \(U(\theta)\) be the **utility** (e.g., negative loss) of model parameters \(\theta\).  
- \(F(\theta)\) be a **fairness penalty** (e.g., squared DP gap).  
- \(\lambda \ge 0\) be a **fairness weight** chosen by the stakeholder.