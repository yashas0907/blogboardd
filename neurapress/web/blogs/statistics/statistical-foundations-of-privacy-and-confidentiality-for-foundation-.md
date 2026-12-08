# Statistical Foundations of Privacy and Confidentiality for Foundation Models  

*An in‑depth tutorial on the statistical tools that enable rigorous privacy guarantees for today’s large‑scale language models.*

---

## Introduction  

Foundation models—massive language models trained on billions of tokens—are reshaping natural‑language processing, but their scale also amplifies privacy concerns. Training data often contain personally identifiable information (PII) or proprietary content, and inadvertent leakage can manifest as **membership‑inference** or **attribute‑inference** attacks.  

A statistically grounded privacy program must answer three questions:  

1. **How do we enforce a formal privacy guarantee during training?**  
2. **How can we reliably detect and quantify privacy violations after deployment?**  
3. **What is the quantitative trade‑off between privacy, utility, and computational cost?**  

This tutorial walks through the modern statistical machinery that addresses each question, focusing on **differential‑privacy (DP) mechanisms**, **hypothesis‑testing audit frameworks**, **Bayesian and bootstrap uncertainty quantification**, and a **formal risk‑benefit analysis** for large‑scale language models.

---

## 1. Differential Privacy for Large‑Scale Language Models  

### 1.1 Core Definition  

A randomized algorithm \(\mathcal{M}\) satisfies **\((\varepsilon,\delta)\)-differential privacy** if for any pair of neighboring datasets \(D, D'\) (differing in a single training example) and any measurable output set \(S\),

\[
\Pr[\mathcal{M}(D)\in S]\le e^{\varepsilon}\Pr[\mathcal{M}(D')\in S]+\delta .
\]

* \(\varepsilon\) quantifies the privacy loss; smaller values give stronger privacy.  
* \(\delta\) allows a negligible probability of failure (typically \(<10^{-5}\) for LLMs).

### 1.2 Mechanisms Commonly Used in LLM Training  

| Mechanism | Noise Distribution | Typical Use in LLMs | Key Parameters |
|-----------|-------------------|----------------------|----------------|
| **Gaussian Mechanism** | \(\mathcal{N}(0,\sigma^{2})\) | Added to per‑step gradient sums (DP‑SGD) | Noise scale \(\sigma\) linked to \(\varepsilon\) via the moments accountant |
| **Laplace Mechanism** | \(\text{Lap}(0,b)\) | Rarely used for deep learning because of heavy tails | Scale \(b = \Delta/\varepsilon\) |
| **Randomized Response** | Flip with probability \(p\) | Token‑level label perturbation in data‑augmentation pipelines | \(p = 1/(1+e^{\varepsilon})\) |
| **DP‑SGD (Abadi et al., 2016)** | Gaussian noise on clipped per‑example gradients | De‑facto standard for training transformer‑based LMs | Gradient clipping norm \(C\), noise multiplier \(\sigma\) |
| **DP‑FTRL (Kairouz et al., 2021)** | Gaussian noise on cumulative gradient updates | Better utility for very deep models | Learning‑rate schedule, noise multiplier |

### 1.3 Finite‑Sample Guarantees  

Large language models are trained for billions of steps, so asymptotic privacy guarantees are insufficient. Two statistical tools provide *finite‑sample* accounting:

1. **Moments Accountant (Abadi et al., 2016)** – tracks higher‑order moments of the privacy loss random variable, yielding tighter \((\varepsilon,\delta)\) bounds for a given number of iterations.  
2. **Rényi Differential Privacy (RDP) (Mironov, 2017)** – expresses privacy loss in terms of Rényi divergence of order \(\alpha\). Composition across steps is additive in the RDP parameter, and conversion to \((\varepsilon,\delta)\) is analytically tractable.

Both methods enable *exact* accounting for a predetermined training horizon \(T\) and batch size \(B\). The resulting bound is a function of the **noise multiplier** \(\sigma\), the **clipping norm** \(C\), and the **sampling probability** \(q = B/N\) (where \(N\) is the dataset size).

### 1.4 Practical Considerations for LLMs  

| Challenge | Statistical Remedy |
|-----------|--------------------|
| **Per‑token gradient explosion** | Apply *token‑level clipping* before aggregating to the example‑level gradient (Balle & Wang, 2018). |
| **Non‑uniform contribution of long examples** | Use *example‑wise weighting* and adjust the effective sampling probability in the accountant. |
| **Memory constraints for per‑example gradients** | Leverage *gradient‑compression* techniques that preserve the distribution of noise (e.g., stochastic quantization with unbiased estimators). |
| **Long training runs (≥10⁹ steps)** | Adopt *privacy‑budget amortization*: split the total budget across phases (pre‑training, fine‑tuning) and use RDP composition to bound each phase separately. |

---

## 2. Hypothesis‑Testing Frameworks for Privacy Audits  

### 2.1 Membership Inference as a Statistical Test  

Given a target example \(x\) and a trained model \(\mathcal{M}\), the auditor formulates the null hypothesis  

\[
H_{0}: x \notin \text{training set}
\]

against the alternative  

\[
H_{1}: x \in \text{training set}.
\]

A **likelihood‑ratio test** compares the probability of the observed model output (e.g., loss \(\ell(x)\) or confidence vector) under the two hypotheses. The test statistic is

\[
\Lambda(x) = \frac{p(\text{output}\mid H_{1})}{p(\text{output}\mid H_{0})}.
\]

A threshold \(\tau\) is chosen to control the **type‑I error** (false positive rate) at a desired level \(\alpha\). The **type‑II error** (false negative rate) determines the test’s *power*.

### 2.2 Test Statistics in Practice  

| Statistic | Description | Typical Distribution (under \(H_{0}\)) |
|-----------|-------------|----------------------------------------|
| **Loss‑based** | \(\ell(x)\) – cross‑entropy loss | Approx. Gaussian (by CLT) for large models |
| **Confidence‑gap** | \(\max_{c} p(c|x) - \text{second max}\) | Skewed, modeled via empirical null |
| **Gradient‑norm** | \(\|\nabla_{\theta}\ell(x)\|\) | Heavy‑tailed; use robust estimators |

Empirical calibration (e.g., using a held‑out “shadow” dataset) yields an estimate of the null distribution without violating DP guarantees, because the audit operates *post‑hoc* on a released model.

### 2.3 Attribute‑Inference Testing  

Attribute inference asks whether a protected attribute \(a\) (e.g., gender) can be predicted from model outputs for a given input. The hypothesis test is

\[
H_{0}: \text{Model outputs are independent of } a \quad\text{vs.}\quad H_{1}: \text{Dependence exists}.
\]

A **chi‑square test of independence** on a contingency table of predicted vs. true attributes, or a **mutual information estimator** (e.g., Kozachenko–Leonenko estimator) with permutation testing, provides rigorous p‑values.

### 2.4 Power Analysis and Multiple‑Testing Control  

When auditing many examples simultaneously, the **false discovery rate (FDR)** must be controlled. The Benjamini–Hochberg procedure applied to the set of p‑values ensures that the expected proportion of false positives stays below a chosen level (e.g., 5 %). Power analysis—computing the expected detection probability given a target \(\varepsilon\)—helps set realistic audit budgets.

---

## 3. Bayesian and Bootstrap Methods for Quantifying Privacy‑Risk Uncertainty  

### 3.1 Bayesian Posterior over the Privacy Parameter  

Instead of reporting a single point estimate \(\varepsilon\), we treat the privacy loss as a random variable \(\mathcal{L}\) and place a prior \(p(\varepsilon)\) (e.g., a weakly informative Gamma distribution). Observations consist of the *noised* gradient statistics recorded during training. Using the likelihood derived from the Gaussian mechanism,

\[
p(\mathbf{g}\mid\varepsilon) = \prod_{t=1}^{T}\mathcal{N}\bigl(\mathbf{g}_{t}\mid \mathbf{0},\sigma^{2}(\varepsilon) I\bigr),
\]

we obtain the posterior \(p(\varepsilon\mid\mathbf{g})\) via Markov‑chain Monte Carlo (MCMC) or variational inference. The posterior quantifies **epistemic uncertainty** stemming from finite‑sample noise and hyper‑parameter choices.

### 3.2 Hierarchical Modeling for Multi‑Phase Training  

Foundation models are often trained in stages (pre‑training → domain‑specific fine‑tuning). A hierarchical Bayesian model treats the privacy budget of each phase as a latent variable linked by a global budget constraint:

\[
\varepsilon_{\text{pre}} \sim \text{Gamma}(\alpha_{0},\beta_{0}),\qquad
\varepsilon_{\text{ft}} \mid \varepsilon_{\text{pre}} \sim \text{Beta}(\kappa\varepsilon_{\text{pre}},\kappa(1-\varepsilon_{\text{pre}})).
\]

Posterior inference yields a joint distribution that respects the overall privacy guarantee while capturing phase‑specific uncertainty.

### 3.3 Bootstrap Resampling of Training Data  

The **privacy‑loss bootstrap** repeatedly samples (with replacement) subsets of the training data, re‑runs the DP accountant on the corresponding gradient statistics, and records the resulting \(\varepsilon\). The empirical distribution of \(\varepsilon\) approximates the sampling variability of the privacy guarantee.  

Advantages:

* Non‑parametric – no distributional assumptions about the noise.  
* Directly incorporates the randomness of *sampling without replacement* that occurs in stochastic training.  

A typical bootstrap with \(B=10{,}000\) resamples provides tight confidence intervals (e.g., 95 % CI for \(\varepsilon\) = [1.8, 2.3]).

### 3.4 Example: Uncertainty for a GPT‑like Model  

Consider a 6‑B‑parameter transformer trained with DP‑SGD (noise multiplier \(\sigma=1.2\), clipping norm \(C=1.0\), batch size \(B=2{,}048\), total steps \(T=5\times10^{6}\)).  

| Method | Point Estimate \(\varepsilon\) | 95 % CI |
|--------|-------------------------------|---------|
| Moments Accountant | 2.1 | — |
| Bayesian Posterior (Gamma prior) | 2.07 | [1.