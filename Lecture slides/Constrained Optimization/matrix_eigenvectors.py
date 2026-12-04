import numpy as np
from matplotlib import pyplot as plt

def test_skew_perturbation(n=4, seed=42):
    #np.random.seed(seed)
    
    # 1. Construct a random real symmetric matrix A_sym
    M = np.random.randn(n, n)
    A_sym = 0.5 * (M + M.T)
    
    # Ensure distinct eigenvalues for A_sym so eigenvectors are uniquely determined
    # (up to sign/phase)
    d_0, E_0 = np.linalg.eigh(A_sym)
    
    # 2. Construct a random real skew-symmetric matrix A_skew
    K = np.random.randn(n, n)
    A_skew = 0.5 * (K - K.T)
    
    print(f"--- Symmetric & Skew-Symmetric Setup (n = {n}) ---")
    print("A_sym eigenvalues:\n", np.round(d_0, 4))
    print("\nAlpha -> 0 Limit Convergence Check:")
    print(f"{'Alpha':>12} | {'||E^-1 - E^H||_F':>20} | {'||A - E D E^-1||_F':>22}")
    print("-" * 60)
    
    log_alpha = np.linspace(0,13,14)
    alphas = 10**(-log_alpha)
    
    o_gap = []
    
    for alpha in alphas:
        # Construct A(alpha)
        A_alpha = A_sym + alpha * A_skew
        
        # Eigendecomposition: A = E D E^-1
        eigenvalues, E = np.linalg.eig(A_alpha)
        
        # Sort eigenvectors by the real part of eigenvalues to maintain consistent ordering
        sort_idx = np.argsort(np.real(eigenvalues))
        eigenvalues = eigenvalues[sort_idx]
        E = E[:, sort_idx]
        
        # Normalize columns of E (unit length)
        E = E / np.linalg.norm(E, axis=0)
        
        # Compute inverse of E
        E_inv = np.linalg.inv(E)
        
        # Reconstruction error check: || A - E D E^-1 ||
        D = np.diag(eigenvalues)
        reconstruction_err = np.linalg.norm(A_alpha - E @ D @ E_inv)
        
        # Measure non-orthogonality: || E^-1 - E^H ||_F
        # (Using conjugate transpose E^H since eigenvectors can be complex for alpha > 0)
        orthogonality_gap = np.linalg.norm(E_inv - E.conj().T)
        
        o_gap.append(orthogonality_gap)
        
        print(f"{alpha:12.1e} | {orthogonality_gap:20.8e} | {reconstruction_err:22.8e}")
        
        
        
    plt.figure()
    plt.plot(o_gap)
    plt.show()


if __name__ == "__main__":
    test_skew_perturbation()