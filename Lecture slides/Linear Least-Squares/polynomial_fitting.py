#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 21:25:27 2026

@author: anand
"""

"""
Polynomial Fitting via Vandermonde Least-Squares
Style: Heath (Scientific Computing)
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif"
})

# Set random seed for reproducibility
np.random.seed(42)

def fit_least_squares_vandermonde(t_points: np.ndarray, y_points: np.ndarray, degree: int):
    """
    Solves for polynomial coefficients x in:
        y_n = sum_{i=0}^{degree} x_i (t_n)^i
    using the Normal Equations x = (V^T V)^(-1) V^T y with Vandermonde matrix V.
    """
    # 1. Construct Vandermonde matrix V with increasing powers: V_ni = (t_n)^i
    V = np.vander(t_points, degree + 1, increasing=True)
    
    # 2. Form Normal Equations: (V^T V) x = V^T y
    V_T_V = V.T @ V
    V_T_y = V.T @ y_points
    
    # 3. Solve for coefficients x_i
    x_hat = np.linalg.solve(V_T_V, V_T_y)
    
    return x_hat, V

# =============================================================================
# Setup Data
# =============================================================================
N = 25                                        # Number of data samples
t = np.linspace(-1, 1, N)                     # Evaluation points
t_dense = np.linspace(-1.05, 1.05, 300)       # High-density evaluation grid for plotting
sigma_noise = 0.50                           # Gaussian noise std. dev.

# -----------------------------------------------------------------------------
# Data Set A: Linear True Model y = x_0 + x_1 * t
# -----------------------------------------------------------------------------
x_true_linear = np.array([2.0, 1.5])          # True x_0 = 2.0, x_1 = 1.5
y_clean_linear = x_true_linear[0] + x_true_linear[1] * t
y_noisy_linear = y_clean_linear + np.random.normal(0, sigma_noise, N)

# Fit 1: Degree 1 (Linear - Exact model class)
x_hat_deg1, _ = fit_least_squares_vandermonde(t, y_noisy_linear, degree=1)
V_dense_deg1 = np.vander(t_dense, 2, increasing=True)
y_pred_deg1 = V_dense_deg1 @ x_hat_deg1

# Fit 2: High-Degree Polynomial (Overfitting linear data)
degree_overfit = 12
x_hat_overfit, _ = fit_least_squares_vandermonde(t, y_noisy_linear, degree=degree_overfit)
V_dense_overfit = np.vander(t_dense, degree_overfit + 1, increasing=True)
y_pred_overfit = V_dense_overfit @ x_hat_overfit

# -----------------------------------------------------------------------------
# Data Set B: General Non-Linear Model (Degree 3 Polynomial)
# -----------------------------------------------------------------------------
x_true_poly = np.array([1.0, -0.5, -2.0, 1.5]) # True coefficients up to t^3
V_true_poly = np.vander(t, 4, increasing=True)
y_clean_poly = V_true_poly @ x_true_poly
y_noisy_poly = y_clean_poly + np.random.normal(0, sigma_noise, N)

# Fit 3: General Degree 3 Fit
x_hat_poly, _ = fit_least_squares_vandermonde(t, y_noisy_poly, degree=3)
V_dense_poly = np.vander(t_dense, 4, increasing=True)
y_pred_poly = V_dense_poly @ x_hat_poly

# =============================================================================
# Plotting
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
LINE = "-" * 50

# --- Plot 1: Linear vs. Overfit (Higher Degree) ---
axes[0].plot(t, y_noisy_linear, 'ko', label='Noisy Data', markersize=6)
axes[0].plot(t_dense, y_pred_deg1, 'b-', linewidth=2, 
             label=f'Linear Fit ($Degree=1$): $\hat{{x}}_0={x_hat_deg1[0]:.2f}, \hat{{x}}_1={x_hat_deg1[1]:.2f}$')
axes[0].plot(t_dense, y_pred_overfit, 'r--', linewidth=2, 
             label=f'Overfitted Fit ($Degree={degree_overfit}$)')
axes[0].plot(t_dense, x_true_linear[0] + x_true_linear[1] * t_dense, 'g:', label='True Line ($2 + 1.5t$)')

axes[0].set_ylim(-0.5, 4.5)
axes[0].set_xlabel('$t$')
axes[0].set_ylabel('$y$')
axes[0].set_title('Linear Data: Degree 1 Fit vs. High-Degree Overfit')
axes[0].legend(loc='upper left', fontsize=9)
axes[0].grid(True, linestyle=':', alpha=0.6)

# --- Plot 2: General Polynomial Fit ---
axes[1].plot(t, y_noisy_poly, 'ko', label='Noisy Data', markersize=6)
axes[1].plot(t_dense, y_pred_poly, 'b-', linewidth=2, label='Degree 3 LS Fit')
axes[1].plot(t_dense, V_dense_poly @ x_true_poly, 'g:', label='True Cubic Model')

axes[1].set_xlabel('$t$')
axes[1].set_ylabel('$y$')
axes[1].set_title('General Polynomial Fit ($Degree=3$)')
axes[1].legend(loc='upper left', fontsize=9)
axes[1].grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig("Vandermonde_Least_Squares_Fitting.pdf")
plt.show()

# Print Estimated Coefficients
print(LINE)
print("True Linear Coefficients:      ", x_true_linear)
print("Estimated Degree 1 Coefficients:", x_hat_deg1)
print(LINE)
print("True Cubic Coefficients:       ", x_true_poly)
print("Estimated Degree 3 Coefficients:", x_hat_poly)
print(LINE)