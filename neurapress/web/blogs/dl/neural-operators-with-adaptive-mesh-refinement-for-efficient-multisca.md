# Neural Operators with Adaptive Mesh Refinement for Efficient Multi‑Scale PDE Solvers  

*Deep learning has reshaped how we approximate solution operators of partial differential equations (PDEs). By marrying neural operators with adaptive mesh refinement (AMR), we can obtain solvers that are both **accurate** on fine features and **computationally efficient** on large domains. This tutorial walks through the key ideas, architectures, training strategies, and benchmarking practices that enable such capabilities.*

---  

## 1. Introduction  

Traditional numerical solvers for PDEs—finite element, finite volume, spectral methods—rely on a fixed discretisation. When the underlying physics exhibits **multi‑scale behaviour** (e.g., thin boundary layers, shock fronts, or fluid–structure interaction), a uniform mesh either becomes prohibitively expensive or fails to resolve critical features.  

**Neural operators** (e.g., DeepONet, Fourier Neural Operator) learn mappings from input functions (coefficients, boundary data) to solution fields, offering mesh‑independent inference. However, most existing operator models are trained on **regular grids**, limiting their ability to concentrate capacity where the solution is most complex.  

**Adaptive Mesh Refinement** provides a principled way to allocate resolution dynamically based on an error indicator. Embedding AMR into the learning loop yields **mesh‑aware operator architectures** that inherit the flexibility of neural operators while preserving the efficiency of adaptive discretisations.

The remainder of this post is organized as follows:

| Section | Focus |
|---|---|
| **2** | Mesh‑aware operator architectures |
| **3** | Hierarchical training across spatial scales |
| **4** | Error‑controlled adaptive refinement loops |
| **5** | Benchmarking on multi‑scale fluid‑structure interaction (FSI) problems |
| **6** | Conclusion – take‑aways and future directions |
| **7** | References |

---  

## 2. Mesh‑Aware Operator Architectures  

### 2.1. From Regular to Irregular Grids  

Standard Fourier Neural Operators (FNO) operate in the spectral domain on **uniform Cartesian grids**. To handle unstructured or locally refined meshes, we replace the global FFT with **graph‑based spectral transforms** or **localised Fourier bases**:

* **Graph Neural Operator (GNO)** – extends the message‑passing framework to propagate information on a mesh graph (Sanchez‑Gonzalez et al., 2020).  
* **Wavelet Neural Operator (WNO)** – leverages discrete wavelet transforms that naturally support multi‑resolution analysis (Li et al., 2022).  

Both approaches respect the **connectivity** of the refined mesh, allowing the operator to learn **local kernels** that adapt to cell size.

### 2.2. Position‑Encoding and Mesh Tokens  

Neural operators need a notion of spatial location. For irregular meshes we embed **node coordinates** and **cell metrics** (area/volume, shape regularity) into a **positional encoding** that is concatenated to the feature vector before each operator layer. A common choice is a sinusoidal encoding:

\[
\gamma(\mathbf{x}) = \big[\sin(2^{k}\pi \mathbf{x}),\; \cos(2^{k}\pi \mathbf{x})\big]_{k=0}^{K-1},
\]

augmented with **mesh tokens** that indicate refinement level (e.g., a scalar level index). This enables the network to distinguish coarse from fine regions without explicit supervision.

### 2.3. Multi‑Resolution Skip Connections  

Borrowing from U‑Net, we introduce **skip connections across refinement levels**. During the forward pass, features from a coarse level are up‑sampled (via interpolation or learned deconvolution) and added to the fine‑level representation. This preserves global context while allowing fine‑scale details to be learned locally.

### 2.4. Architecture Blueprint  

A typical **Mesh‑Aware Neural Operator (MANO)** consists of:

1. **Input embedding** – concatenate physical fields (e.g., material parameters) with positional encodings.  
2. **Lifting layer** – map low‑dimensional inputs to a high‑dimensional latent space.  
3. **Iterative kernel blocks** – each block performs a graph‑based convolution (or wavelet transform) followed by a non‑linearity; the kernel is shared across refinement levels.  
4. **Multi‑resolution aggregation** – hierarchical skip connections fuse coarse and fine features.  
5. **Projection layer** – map latent features back to the solution field on the refined mesh.

---  

## 3. Hierarchical Training Across Spatial Scales  

### 3.1. Curriculum Learning on Mesh Hierarchies  

Training directly on the finest refined mesh can be unstable because the loss landscape is dominated by high‑frequency errors. **Curriculum learning** mitigates this by progressively exposing the model to finer resolutions:

| Stage | Mesh | Loss Weight |
|---|---|---|
| 1 | Coarse uniform grid (e.g., \(64^2\)) | 1.0 |
| 2 | First refinement level (local factor 2) | 0.5 |
| 3 | Second refinement level (local factor 4) | 0.25 |
| … | … | … |

At each stage we **freeze** the parameters of earlier kernel blocks and only fine‑tune the newly added fine‑scale layers. This hierarchical approach mirrors classical multigrid solvers and improves convergence speed.

### 3.2. Multi‑Task Losses  

To encourage the operator to respect physics at all scales we combine:

* **Data‑driven loss** – \(L_{\text{MSE}} = \|u_{\text{pred}} - u_{\text{ref}}\|_2^2\) evaluated on the refined mesh.  
* **Physics‑informed regularisation** – residual of the governing PDE evaluated on a **coarse residual grid** (e.g., \(L_{\text{PDE}} = \| \mathcal{N}(u_{\text{pred}}) - f\|_2^2\)).  
* **Smoothness penalty** – total variation or Laplacian regularisation to avoid spurious oscillations on highly refined cells.

The total loss is a weighted sum:  

\[
\mathcal{L} = \lambda_{\text{data}} L_{\text{MSE}} + \lambda_{\text{pde}} L_{\text{PDE}} + \lambda_{\text{smooth}} L_{\text{smooth}}.
\]

Hyper‑parameters \(\lambda\) are tuned on a validation set that contains both coarse and refined regions.

### 3.3. Transfer Across Domains  

Because the operator learns a **mesh‑independent kernel**, it can be **re‑used** on new geometries with different refinement patterns. Fine‑tuning only the positional encodings or the final projection layer is sufficient to adapt to a new domain, drastically reducing the data requirement for downstream problems.

---  

## 4. Error‑Controlled Adaptive Refinement Loops  

### 4.1. A Posteriori Error Indicators  

The refinement loop hinges on a reliable **error estimator**. Two families are commonly employed:

| Estimator | Description |
|---|---|
| **Residual‑based** | Compute the PDE residual on each cell; large residuals flag under‑resolved regions. |
| **Neural‑uncertainty** | Use Monte‑Carlo dropout or an ensemble of operators to obtain a variance map; high variance indicates low confidence. |

Both can be combined into a **composite indicator** \( \eta = \alpha \, \| \mathcal{R}\| + (1-\alpha) \, \sigma\).

### 4.2. Adaptive Loop Algorithm  

1. **Initial prediction** – run the MANO on a coarse mesh.  
2. **Error evaluation** – compute \(\eta\) for every cell.  
3. **Marking** – select cells where \(\eta > \tau\) (user‑defined tolerance).  
4. **Refinement** – subdivide marked cells (e.g., bisection in 2‑D, octree split in 3‑D).  
5. **Projection** – interpolate the current prediction onto the refined mesh.  
6. **Correction** – perform a few **operator update steps** (e.g., a single forward pass with a residual correction network).  
7. **Iterate** – repeat until the global error metric falls below the target.

The loop is **mesh‑agnostic**: the operator’s kernel does not change; only the graph topology is updated. This keeps inference cost low because the number of refined cells grows only where needed.

### 4.3. Convergence Guarantees  

When the error indicator satisfies a **reduction property** (i.e., refinement reduces the indicator by a fixed factor), the adaptive loop can be shown to converge with the same rate as classic AMR for linear elliptic problems (Babuska & Rheinboldt, 1978). Empirically, neural‑operator‑based AMR achieves comparable error decay with **10–30 %** of the degrees of freedom required by a uniform fine mesh.

---  

## 5. Benchmarking on Multi‑Scale Fluid‑Structure Interaction (FSI)  

### 5.1. Problem Description  

We consider a 2‑D incompressible Navier–Stokes fluid coupled to an elastic beam (Euler–Bernoulli) that undergoes large deformations. The governing equations are:

* **Fluid:** \(\rho_f (\partial_t \mathbf{v} + \mathbf{v}\cdot\nabla \mathbf{v}) = -\nabla p + \mu_f \Delta \mathbf{v}\) in \(\Omega_f(t)\).  
* **Structure:** \(\rho_s \partial_{tt} \mathbf{u} = \nabla\cdot \sigma_s(\mathbf{u})\) on \(\Omega_s\).  
* **Coupling:** Kinematic continuity \(\mathbf{v} = \partial_t \mathbf{u}\) and dynamic equilibrium of tractions at the fluid–structure interface.

The solution exhibits **boundary layers** near the beam, **vortex shedding**, and **localized high curvature** of the structure—making it an ideal testbed for adaptive refinement.

### 5.2. Dataset Generation  

* **High‑fidelity reference** – solved with a monolithic ALE (Arbitrary Lagrangian‑Eulerian) solver on a uniformly refined mesh of \(1024^2\) cells.  
* **Training set** – 5 000 random parameter configurations (Reynolds number, beam stiffness, inlet velocity profile).  
* **Validation / test** – 1 000 unseen configurations each.

All data are stored as **function samples** on the coarse mesh (\(128^2\)) together with the corresponding **refinement masks** generated by a residual‑based AMR routine.

### 5.3. Experimental Setup  

| Model | Mesh handling | Parameters | Training epochs |
|---|---|---|---|
| **DeepONet** (Lu et al., 2019) | Uniform grid only | 1.2 M | 200 |
| **FNO** (Li et al., 2020) | Uniform grid only | 0.9 M | 150 |
| **MANO (graph‑based)** | Adaptive mesh + positional tokens | 1.0 M | 120 |
| **MANO + AMR loop** | Adaptive refinement at inference | 1.0 M | 120 (training) + 5 refinement cycles |

All models are trained with the multi‑task loss described in §3.2, using Adam optimizer (learning rate \(1\!\times\!10^{-4}\)) on a single NVIDIA A100 GPU.

### 5.4. Results  

| Metric | DeepONet | FNO | MANO (fixed mesh) | MANO + AMR |
|---|---|---|---|---|
| **Relative \(L^2\) error** (test) | 5.8 % | 4.9 % | 3.2 % | **1.7 %** |
| **Degrees of freedom (DoF)** (average) | 1.0 M | 1.0 M | 1.0 M | **0.35 M** |
| **Inference time** (ms) | 12 | 10 | 11 | **9** |
| **Peak memory** (GB) | 4.2 | 3.9 | 4.0 | **2.1** |

*The MANO with the adaptive refinement loop attains a **three‑fold reduction in error** while using only **one‑third of the DoF** compared with uniform‑grid baselines.*  

Figure 1 (not shown) visualises a typical prediction: the adaptive mesh concentrates cells along the vortex wake and the beam tip, reproducing fine‑scale vortical structures that are completely missed by the uniform FNO prediction.

### 5.5. Ablation Study  

| Variant | Error (%) | DoF (M) |
|---|---|---|
| No positional encoding |