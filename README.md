# Solving the 2D Laplace Equation with a Physics-Informed Neural Network (PINN)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/status-learning%2Fportfolio-success.svg)

A clean, well-documented implementation of a **Physics-Informed Neural Network (PINN)** that solves the 2D **Laplace equation** on the square domain $\Omega = [-1, 1] \times [-1, 1]$ — using **no training data inside the domain**. The network learns the solution purely from the **physics** (the PDE) and the **boundary conditions**.

> Inspired by [matteobonotto/Physics-informed-neural-networks](https://github.com/matteobonotto/Physics-informed-neural-networks), reorganized into a cleaner, better-documented and better-visualized walkthrough, with a few personal additions (custom boundary condition, residual map, training animation).

---

## Table of Contents
- [The Problem](#the-problem)
- [How a PINN Solves It](#how-a-pinn-solves-it)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Method Details](#method-details)
- [What I Added Over the Original](#what-i-added-over-the-original)
- [Ideas to Go Further](#ideas-to-go-further)
- [References](#references)
- [License](#license)

---

## The Problem

The **Laplace equation** describes steady-state phenomena such as heat distribution at equilibrium, electrostatic potential in a charge-free region, and incompressible irrotational flow. We look for a function $u(x, y)$ satisfying:

$$\nabla^2 u = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = 0 \quad \text{inside } \Omega$$

$$u(x, y) = g(x, y) \quad \text{on the boundary } \partial\Omega$$

In this project the boundary profile is a smooth, non-trivial condition ($\sin(\pi x)$ on the horizontal edges, $\cos(\pi y)$ on the vertical edges), which produces a rich interior field.

---

## How a PINN Solves It

A neural network $u_\theta(x, y)$ is trained so that:

1. Its **Laplacian is approximately zero** at random *collocation points* inside the domain (the physics is the supervision — no labels needed).
2. It **matches the prescribed values** on the boundary points.

The derivatives needed for the Laplacian are obtained *for free* via TensorFlow automatic differentiation (`tf.GradientTape`). The total loss combines both requirements:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{N_r}\sum_i \left|\nabla^2 u_\theta(x_i, y_i)\right|^2}_{\text{physics loss}} + \underbrace{\frac{1}{N_b}\sum_j \left|u_\theta(x_j, y_j) - g_j\right|^2}_{\text{boundary loss}}$$

The model is trained through the standard Keras `model.fit()` API, with the physics pushed into a **custom loss function**.

---

## Results

The PINN reaches a **relative $L^2$ error of about 1.2%** against the reference solution after 2000 epochs.

| Metric | Value |
| --- | --- |
| MSE vs reference | ~1.4 × 10⁻⁵ |
| Relative L² error | ~1.2% |

The notebook produces:
- A **3-panel comparison**: PINN prediction · reference solution · absolute error
- A **3D surface** of the learned solution
- A **PDE-residual map** showing where the physics is least satisfied
- A **training animation** of the solution emerging epoch by epoch

<!-- Replace the path below once you commit the generated GIF -->
![Training evolution](figures/training_evolution.gif)

> Tip: run the notebook once, then commit the figures it generates (e.g. `figures/training_evolution.gif`) so they show up here on GitHub.

---

## Repository Structure

```
pinn-laplace-2d/
├── README.md
├── requirements.txt
├── 01_PINN_Laplace.ipynb     # the full, documented walkthrough

```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/pinn-laplace-2d.git
cd pinn-laplace-2d

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):

```
tensorflow>=2.10
numpy
scikit-learn
matplotlib
seaborn
py-pde
pillow
```

> Running on **Google Colab**? Just add a cell with `!pip install py-pde` at the top — everything else is already available.

---

## Usage

Open the notebook and run all cells top to bottom:

```bash
jupyter notebook notebooks/01_PINN_Laplace.ipynb
```

The notebook is organized into clear sections: setup → geometry → reference solution → the PINN → training → results → diagnostics → training animation. Training 2000 epochs takes a few minutes on CPU.

---

## Method Details

| Component | Choice |
| --- | --- |
| Framework | TensorFlow 2.x / Keras |
| Network | MLP, `2 → [20] × 8 → 1` |
| Activation | Swish |
| Initialization | He-normal |
| Precision | float64 (second derivatives are precision-sensitive) |
| Collocation points | 400 random interior points (20²) |
| Boundary points | 200 points around the four edges |
| Optimizer | Adam (learning rate 1e-3) |
| Epochs | 2000 |
| Loss | physics residual + boundary mismatch (1:1 weighting) |
| Reference solver | `py-pde` (classical finite differences) |

**The PDE residual** is computed with nested `tf.GradientTape`s: the inner tape gives the first derivative, the outer tape differentiates again to obtain $u_{xx}$ and $u_{yy}$. The residual $r = u_{xx} + u_{yy}$ is zero for a perfect solution.

---

## What I Added Over the Original

1. **A custom boundary condition** ($\sin(\pi x)$ / $\cos(\pi y)$) instead of the basic ones, for a richer field.
2. **A clean 3-panel comparison** (prediction / reference / error) with a shared color scale, plus a 3D surface.
3. **A PDE-residual map** $|\nabla^2 u_\theta|$ that reveals *where* the physics is least satisfied — a diagnostic the original notebook does not show.
4. **A training animation** (a small Keras callback snapshots the prediction every 100 epochs and assembles a GIF) so you can watch the PINN learn.

The core method is faithful to the original: TensorFlow `.fit()` with a custom physics loss, nested `GradientTape` autodiff, swish + He-normal MLP, Adam optimizer.

---

## Ideas to Go Further

- **Loss balancing**: weight the boundary term ($\lambda_{bc}\cdot\text{loss}_{bc}$) — at initialization the two loss terms can differ by orders of magnitude.
- **L-BFGS refinement** after Adam for a sharper minimum.
- **Adaptive collocation**: add points where the residual map is brightest.
- **Activation ablation**: compare swish vs tanh vs sin.
- Move reusable functions into a `src/` package and import them, keeping the notebook as a clean narrative.

---

## References

1. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics **378** (2019): 686–707.
2. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations.* arXiv:1711.10561 (2017).
3. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics Informed Deep Learning (Part II): Data-driven Discovery of Nonlinear Partial Differential Equations.* arXiv:1711.10566 (2017).
4. Original inspiration: [matteobonotto/Physics-informed-neural-networks](https://github.com/matteobonotto/Physics-informed-neural-networks).

---

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
