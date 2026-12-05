
import numpy as np


def conjugate_gradient(hvp, b, tol=1e-8, max_iter=100):
    # Initialization
    d = np.zeros_like(b, dtype=float)
    r = b.copy()
    p = r.copy()

    rr = np.sum(r * r)

    if np.sqrt(rr) <= tol:
        return d, 0

    for k in range(max_iter):

        # Hessian-vector product
        Hp = hvp(p)

        # Calculate curvature
        pHp = np.sum(p * Hp)

        if pHp <= 0 or not np.isfinite(pHp):
            return d, k

        # Calculate step size
        alpha = rr / pHp

        # Update solution
        d = d + alpha * p

        # Update residual
        r = r - alpha * Hp

        rr_new = np.sum(r * r)

        # Check convergence
        if np.sqrt(rr_new) <= tol:
            return d, k + 1

        # Calculate beta
        beta = rr_new / rr

        # Update search direction
        p = r + beta * p

        rr = rr_new

    return d, max_iter

def armijo_line_search(
    objective, w, g, d,
    alpha=1.0, c=1e-4, rho=0.5,
    max_iter=50
):
    # Current objective value
    current_loss = objective(w)

    # Directional derivative
    gTd = np.sum(g * d)

    # Check whether d is a descent direction
    if gTd >= 0 or not np.isfinite(gTd):
        return 0.0

    for k in range(max_iter):

        # Candidate weights
        new_w = w + alpha * d

        # Candidate objective value
        new_loss = objective(new_w)

        # Armijo condition
        if np.isfinite(new_loss) and (
            new_loss <= current_loss + c * alpha * gTd
        ):
            return alpha

        # Reduce step size
        alpha = rho * alpha

    return 0.0

def newton_cg(
    objective,
    gradient_and_curvature,
    hessian_vector_product,
    w0,
    tol=1e-6,
    max_iter=100,
    cg_tol=1e-8,
    cg_max_iter=100
):
    w = np.array(w0, dtype=float, copy=True)

    history = []

    total_cg_iterations = 0
    total_hvp_calls = 0
    total_objective_calls = 0
    total_gradient_calls = 0

    status = "max_iterations"

    def counted_objective(weights):
        nonlocal total_objective_calls
        total_objective_calls += 1
        return objective(weights)

    for k in range(max_iter + 1):

        # Step 1: Objective, gradient and curvature
        loss = counted_objective(w)
        g, curvature = gradient_and_curvature(w)
        total_gradient_calls += 1

        grad_norm = np.linalg.norm(g)

        # Record convergence information
        history.append({
            "iteration": k,
            "objective": loss,
            "gradient_norm": grad_norm,
            "cg_iterations": total_cg_iterations,
            "hvp_calls": total_hvp_calls
        })

        # Step 2: Check convergence
        if not np.isfinite(loss) or not np.isfinite(grad_norm):
            status = "numerical_failure"
            break

        if grad_norm <= tol:
            status = "converged"
            break

        if k == max_iter:
            break

        # Step 3: Define Hessian-vector product
        def hvp(v):
            nonlocal total_hvp_calls
            total_hvp_calls += 1
            return hessian_vector_product(v, curvature)

        # Step 4: Solve Hd = -g using CG
        d, cg_iterations = conjugate_gradient(
            hvp,
            -g,
            tol=cg_tol,
            max_iter=cg_max_iter
        )

        total_cg_iterations += cg_iterations

        # Step 5: Ensure descent direction
        gTd = np.sum(g * d)

        if not np.isfinite(gTd) or gTd >= 0:
            d = -g

        # Step 6: Armijo line search
        alpha = armijo_line_search(
            counted_objective, w, g, d
        )

        if alpha == 0:
            status = "line_search_failed"
            break

        # Step 7: Update weights
        w = w + alpha * d

    return {
        "weights": w,
        "history": history,
        "converged": status == "converged",
        "status": status,
        "outer_iterations": len(history) - 1,
        "cg_iterations": total_cg_iterations,
        "hvp_calls": total_hvp_calls,
        "objective_calls": total_objective_calls,
        "gradient_calls": total_gradient_calls
    }

