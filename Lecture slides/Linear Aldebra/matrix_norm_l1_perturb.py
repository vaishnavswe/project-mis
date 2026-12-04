#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 25 17:54:18 2023

@author: anand
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif"
})

# Parameters
m = 9                          # Number of rows
n = 6                          # Number of columns
N = 5000                       # Perturbation samples per epsilon level
n_eps = 50                     # Number of perturbation levels
K = 5                          # Number of trials (matrices)

epsilons = np.linspace(0, 1, n_eps)

plt.figure(figsize=(9, 5))

for k in range(K):
    # 1. Random matrix A
    A = np.random.randn(m, n)
    
    # 2. Exact L1 Norm and winning column index
    col_sums = np.sum(np.abs(A), axis=0)
    k_star = np.argmax(col_sums)
    exact_l1 = col_sums[k_star]
    
    # Optimal input vector x* = e_{k_star}
    x_star = np.zeros(n)
    x_star[k_star] = 1.0

    mean_ratios = np.zeros(n_eps)
    max_ratios = np.zeros(n_eps)

    # 3. Test perturbations x = (1 - eps) * x* + eps * v, normalized so ||x||_1 = 1
    for i, eps in enumerate(epsilons):
        # Generate random perturbation directions v in R^n
        v = np.random.randn(n, N)
        v = v / np.sum(np.abs(v), axis=0, keepdims=True)  # Normalize v onto L1 sphere
        
        # Perturbed x vectors
        x = (1.0 - eps) * x_star[:, None] + eps * v
        x = x / np.sum(np.abs(x), axis=0, keepdims=True)  # Ensure exact ||x||_1 = 1
        
        # Compute output y = A @ x
        y = A @ x
        
        # Ratios ||Ax||_1 / ||x||_1 (since ||x||_1 = 1)
        ratios = np.sum(np.abs(y), axis=0)
        
        max_ratios[i] = np.max(ratios)
        mean_ratios[i] = np.mean(ratios)

    # Plot max ratio vs perturbation strength
    line = plt.plot(epsilons, max_ratios, label=f"Trial {k+1} (True $\|A\|_1 = {exact_l1:.2f}$)")
    # Mark the exact maximum at eps = 0
    plt.plot(0, exact_l1, marker='o', color=line[0].get_color(), markersize=7)

plt.axvline(0, color='gray', linestyle='--', alpha=0.6, label=r"Exact $x^{\ast} = e_{k^{\ast}}$ ($\epsilon=0$)")
plt.xlabel(r"Perturbation Strength $\epsilon$ (Distance from $e_{k^{\ast}}$ on $L_1$ sphere)")
plt.ylabel(r"$\frac{\|Ax\|_1}{\|x\|_1}$")
plt.title(r"Falloff of Matrix $L_1$ Norm Ratio Under Perturbation of $x^{\ast} = e_{k^{\ast}}$")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("L1_norm_perturbation_falloff.pdf")
plt.show()








