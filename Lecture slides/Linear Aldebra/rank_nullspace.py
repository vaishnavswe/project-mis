#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  2 09:29:40 2026

@author: anand
"""

import numpy as np
from scipy import linalg as la  

def create_rank_r_matrix(m: int, n: int, r: int) -> np.ndarray:
    """
    Generates an m x n matrix with exact rank r < min(m, n).
    """
    if r >= m or r >= n:
        raise ValueError("Rank r must be strictly less than both m and n.")

    # Generate r linearly independent row vectors in R^n
    basis_rows = np.random.randn(r, n)
    while np.linalg.matrix_rank(basis_rows) < r:
        basis_rows = np.random.randn(r, n)

    # Generate m x r linear combinations coefficient matrix of rank r
    coeffs = np.random.randn(m, r)
    while np.linalg.matrix_rank(coeffs) < r:
        coeffs = np.random.randn(m, r)

    # Matrix A = coeffs @ basis_rows has shape (m, n) and rank r
    return coeffs @ basis_rows


if __name__ == "__main__":
    # Parameters: m rows, n columns, rank r
    m, n, r = 4, 3, 2

    # 1. Generate matrix A of rank r
    A = create_rank_r_matrix(m, n, r)
    print(f"Matrix A (shape {A.shape}):\n{A}")
    print("-" * 80)

    # 2. Verify Rank
    computed_rank = np.linalg.matrix_rank(A)
    print(f"Rank of A: {computed_rank} (Target r = {r})")
    print("-" * 80)

    # 3. Right Nullspace N(A) - basis vectors in R^n (dimension n - r)
    er_ns = la.null_space(A)
    print(f"Right Nullspace N(A) shape (n x {n - r}):\n{er_ns.shape}")
    print("er_ns:\n", er_ns)
    print("-" * 80)

    # 4. Left Nullspace N(A^T) - basis vectors in R^m (dimension m - r)
    ec_ns = la.null_space(A.T)
    print(f"Left Nullspace N(A^T) shape (m x {m - r}):\n{ec_ns.shape}")
    print("ec_ns:\n", ec_ns)
    print("-" * 80)

    # 5. Verification: A @ N(A) = 0 and A^T @ N(A^T) = 0
    right_ns_error = np.max(np.abs(A @ er_ns))
    left_ns_error =  np.max(np.abs(A.T @ ec_ns))
    
    print("Max absolute value of A @ N(A):", f"{right_ns_error:.5e}")
    print("Max absolute value of A^T @ N(A^T):", f"{left_ns_error:.5e}")
    print("-" * 80)