# Diffusion Models for Solving Inverse Problems and Data‑Driven Scientific Simulations  

*An in‑depth tutorial on score‑based generative modeling, physics‑aware conditioning, hybrid solvers, and uncertainty quantification.*

---

## 1. Introduction  

Inverse problems—recovering hidden fields or parameters from indirect, noisy measurements—are at the heart of many scientific and engineering disciplines: seismic imaging, magnetic resonance tomography, fluid‐flow reconstruction, and climate data assimilation, to name a few. Classical approaches (e.g., variational regularization, Bayesian inference) rely on handcrafted priors and often struggle with high‑dimensional, non‑Gaussian structures.

**Diffusion models** have emerged as a powerful class of deep generative models that learn data distributions by reversing a gradual noising process. Since the seminal works on denoising diffusion probabilistic models (DDPM) (Ho *et al.*, 2020) and score‑based generative modeling (Song & Ermon, 2020), the community has adapted these ideas to inverse problems, leveraging the explicit connection to stochastic differential equations (SDEs). This tutorial walks through the core concepts and recent advances that enable diffusion models to serve as **data‑driven solvers** for partial differential equation (PDE) inverse problems, while respecting physical constraints, offering hybrid physics‑diffusion schemes, and delivering reliable **uncertainty quantification (UQ)**.

---

## 2. Score‑Based Generative Modeling for PDE Inverse Problems  

### 2.1 From Denoising to Score Matching  

A diffusion model defines a forward **noising SDE**  

\[
\mathrm{d}\mathbf{x}_t = f(t)\mathbf{x}_t\mathrm{d}t + g(t)\mathrm{d}\mathbf{w}_t, \qquad t\in[0,1],
\]

that gradually transforms data \(\mathbf{x}_0\) into a tractable prior (often isotropic Gaussian) at \(t=1\). The reverse SDE, required for generation, involves the **score function** \(\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)\), i.e., the gradient of the log‑density of the noisy marginal at time \(t\).  

**Score‑matching** learns an approximator \(s_\theta(\mathbf{x}_t,t)\) of this gradient by minimizing the denoising score matching objective (Vincent, 2011). The learned score can be plugged into the reverse SDE to sample from the data distribution.

### 2.2 Conditioning on Measurements  

For an inverse problem we have measurements \(\mathbf{y}= \mathcal{A}(\mathbf{x}_0)+\boldsymbol{\eta}\) where \(\mathcal{A}\) is a forward operator (e.g., Radon transform) and \(\boldsymbol{\eta}\) denotes noise. The goal is to sample from the **posterior**  

\[
p(\mathbf{x}_0\mid\mathbf{y})\propto p(\mathbf{x}_0)\,p(\mathbf{y}\mid\mathbf{x}_0).
\]

In the diffusion framework, the posterior score can be expressed as  

\[
\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t\mid\mathbf{y}) 
= \underbrace{\nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t)}_{\text{learned prior score}} 
+ \underbrace{\nabla_{\mathbf{x}_t}\log p(\mathbf{y}\mid\mathbf{x}_t)}_{\text{data fidelity term}} .
\]

The second term is analytically tractable for many linear operators (e.g., Gaussian likelihood) and can be added to the learned prior score at each diffusion step. This **conditional diffusion** strategy was first formalized by Chung *et al.* (2022) and later refined for PDE settings by Sun *et al.* (2023).

### 2.3 Practical Algorithm  

1. **Train a score network** \(s_\theta(\mathbf{x},t)\) on simulated PDE solutions (e.g., Navier–Stokes velocity fields).  
2. **Define the likelihood gradient** \(\nabla_{\mathbf{x}_t}\log p(\mathbf{y}\mid\mathbf{x}_t)\). For a Gaussian noise model with covariance \(\sigma^2\mathbf{I}\),

   \[
   \nabla_{\mathbf{x}_t}\log p(\mathbf{y}\mid\mathbf{x}_t) = \frac{1}{\sigma^2}\mathcal{A}^\top\bigl(\mathbf{y}-\mathcal{A}(\mathbf{x}_t)\bigr).
   \]

3. **Run the reverse SDE** (or its deterministic counterpart, DDIM) while adding the likelihood gradient at each step.  
4. **Obtain posterior samples** that respect both the learned data distribution and the measurement constraints.

---

## 3. Conditioning Diffusion Processes on Physical Constraints and Conservation Laws  

### 3.1 Why Physical Conditioning Matters  

Purely data‑driven priors may generate samples that violate fundamental physics (e.g., mass non‑conservation, divergence‑free velocity fields). Embedding **hard constraints** into the diffusion process improves fidelity and reduces the number of required sampling steps.

### 3.2 Projection‑Based Conditioning  

A straightforward approach is to **project** intermediate samples onto the constraint manifold after each diffusion step:

\[
\tilde{\mathbf{x}}_{t-\Delta t}= \Pi_{\mathcal{C}}\bigl(\mathbf{x}_{t-\Delta t}\bigr),
\]

where \(\Pi_{\mathcal{C}}\) denotes the orthogonal projection onto the set \(\mathcal{C}\) defined by the physical law (e.g., \(\nabla\cdot\mathbf{u}=0\) for incompressible flow). The projection can be implemented with fast solvers (FFT‑based Poisson solvers for divergence‑free constraints).

### 3.3 Energy‑Based Conditioning  

An alternative is to augment the score with the gradient of a **physics‑based energy functional** \(\mathcal{E}(\mathbf{x})\):

\[
s_{\text{phys}}(\mathbf{x},t) = s_\theta(\mathbf{x},t) - \lambda \nabla_{\mathbf{x}}\mathcal{E}(\mathbf{x}),
\]

where \(\lambda\) balances data fidelity and physics. For conservation of total mass, \(\mathcal{E}(\mathbf{x}) = \bigl(\int_\Omega \rho(\mathbf{x})\mathrm{d}\Omega - M_0\bigr)^2\).

### 3.4 Conditional Diffusion with PDE Solvers  

When the forward operator \(\mathcal{A}\) itself encodes a PDE (e.g., solving a diffusion equation for a given source term), the likelihood gradient can be obtained by **adjoint methods**. This yields a *physics‑informed* conditional diffusion that respects the governing equations at every step (Lugmayr *et al.*, 2022).

---

## 4. Hybrid Diffusion‑Physics Solvers with Iterative Refinement  

### 4.1 Motivation  

Diffusion models excel at capturing complex, high‑dimensional statistics, while classical PDE solvers provide **exact** satisfaction of the governing equations. A **hybrid scheme** iteratively exchanges information between the two, achieving rapid convergence and high physical fidelity.

### 4.2 Algorithmic Blueprint  

| Iteration | Diffusion Step | Physics Step |
|-----------|----------------|--------------|
| **k = 0** | Initialize with a coarse posterior sample \(\mathbf{x}^{(0)}\) (e.g., from a few DDIM steps). | — |
| **k → k+1** | Run a short reverse diffusion trajectory (few steps) using the conditional score to incorporate measurement data. | Solve the PDE (or its linearized form) with \(\mathbf{x}^{(k+1/2)}\) as initial guess, then enforce constraints (e.g., divergence‑free projection). |
| **Convergence** | Stop when the change in a physics‑consistent metric (e.g., residual norm) falls below a tolerance. | — |

The diffusion segment injects **statistical prior information**, while the physics segment enforces **exact PDE satisfaction**. This loop can be interpreted as a learned variant of **plug‑and‑play ADMM** (Venkatakrishnan *et al.*, 2013).

### 4.3 Recent Implementations  

- **PDE‑Diffusion Fusion** (Jin *et al.*, 2023) applied the hybrid loop to 3‑D seismic inversion, achieving a 5× speed‑up over pure MCMC while preserving uncertainty estimates.  
- **Iterative Diffusion‑Based Data Assimilation** (Zhang & Reich, 2024) demonstrated stable assimilation of satellite radiances into atmospheric models using a diffusion prior.

---

## 5. Uncertainty Quantification and Efficient Sampling for High‑Dimensional Scientific Data  

### 5.1 Posterior Sampling as UQ  

Because diffusion models generate **independent samples** from the posterior, they naturally provide Monte‑Carlo estimators of any quantity of interest (QoI): mean fields, credible intervals, or higher‑order statistics. This contrasts with deterministic regularization methods that yield a single point estimate.

### 5.2 Reducing Sample Cost  

High‑dimensional scientific problems (e.g., 3‑D fluid fields with millions of voxels) make naïve diffusion sampling prohibitive. Several strategies have emerged:

| Technique | Core Idea | Representative Works |
|-----------|-----------|-----------------------|
| **Deterministic samplers (DDIM)** | Replace stochastic SDE steps with deterministic ODE updates, preserving the marginal distribution under certain conditions. | Song *et al.*, 2020 |
| **Higher‑order solvers (DPM‑Solver)** | Apply exponential integrators to the reverse SDE, achieving comparable quality with < 10 steps. | Lu *et al.*, 2022 |
| **Adaptive timestep schedules** | Allocate more steps to regions where the score changes rapidly (e.g., early diffusion times). | Karras *et al.*, 2022 |
| **Latent‑space diffusion** | Train the diffusion model in a compressed latent space (e.g., VAE‑encoded fields) and map back with a decoder. | Vahdat & Kautz, 2020 |
| **Control variates for Monte‑Carlo** | Use a cheap physics‑based surrogate as a control variate to reduce variance of posterior estimates. | Liu *et al.*, 2023 |

Combining **DPM‑Solver** with a **latent‑space representation** can reduce the effective dimensionality by two orders of magnitude while preserving fine‑scale structures critical for scientific interpretation.

### 5.3 Quantifying Model Uncertainty  

Two sources of uncertainty are relevant:

1. **Aleatoric (measurement) uncertainty** – captured directly by the likelihood term in the conditional score.  
2. **Epistemic (model) uncertainty** – arising from limited training data or imperfect physics.  

Epistemic uncertainty can be estimated by **ensembling** multiple diffusion models trained on different data splits, or by employing **Bayesian neural networks** for the score function (e.g., Monte‑Carlo dropout). Recent work by **Wang & Särkkä (2023)** introduced a **Stochastic Gradient Langevin Dynamics (SGLD)** version of diffusion training that yields a posterior over the score network parameters, enabling full Bayesian UQ.

### 5.4 Visualizing and Reporting Uncertainty  

For scientific audiences, uncertainty is often communicated via:

- **Credible intervals** on scalar QoIs (e.g., drag coefficient).  
- **Pixel‑wise standard deviation maps** for imaging problems.  
- **Ensemble spread** visualizations for vector fields (e.g., wind velocity).  

Providing these diagnostics alongside the mean reconstruction helps decision makers assess the reliability of model‑based predictions.

---

## 6. Conclusion  

Diffusion models have transitioned from generative art tools to **robust, physics‑aware solvers** for inverse problems across the sciences. By:

1. **Learning high‑fidelity priors** through score‑based training,  
2. **Conditioning the reverse diffusion** on measurement likelihoods and explicit physical constraints,  
3. **Hybridizing with traditional PDE solvers** for iterative refinement, and  
4. **Exploiting deterministic samplers and latent representations** to make uncertainty quantification tractable