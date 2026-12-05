from time import perf_counter

import numpy as np


def inner_product(a, b):
    """Return the inner product for vector or matrix parameters."""
    return float(np.sum(a * b))


def conjugate_gradient(hvp, rhs, max_iterations, relative_tolerance):
    """Approximately solve H d = rhs using Hessian–vector products."""
    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = residual.copy()

    residual_squared = inner_product(residual, residual)
    threshold = relative_tolerance * np.sqrt(residual_squared)
    iterations = 0

    while iterations < max_iterations and np.sqrt(residual_squared) > threshold:
        product = hvp(direction)
        curvature = inner_product(direction, product)
        if not np.isfinite(curvature) or curvature <= 0:
            break

        step = residual_squared / curvature
        solution += step * direction
        residual -= step * product
        next_residual_squared = inner_product(residual, residual)
        iterations += 1

        if not np.isfinite(next_residual_squared):
            break
        if np.sqrt(next_residual_squared) <= threshold:
            break

        direction = residual + (next_residual_squared / residual_squared) * direction
        residual_squared = next_residual_squared

    return solution, iterations


def armijo_backtracking(objective, weights, direction, value, slope):
    """Try a full step, then halve it until the Armijo condition holds."""
    alpha = 1.0

    while alpha >= 1e-12:
        trial_weights = weights + alpha * direction
        trial_value = objective(trial_weights)
        if np.isfinite(trial_value) and trial_value <= value + 1e-4 * alpha * slope:
            return trial_weights, trial_value, alpha
        alpha *= 0.5

    return None


def newton_cg_optimize(
    objective,
    gradient_and_state,
    hessian_vector_product,
    initial_weights,
    max_outer_iterations=40,
    max_cg_iterations=100,
    cg_rtol=1e-3,
    gradient_rtol=1e-6,
    gradient_atol=1e-8,
):
    """Minimize an objective using matrix-free Newton–CG."""
    counts = {"objective": 0, "gradient": 0, "hvp": 0, "cg_iterations": 0}
    start = perf_counter()

    def evaluate_objective(weights):
        counts["objective"] += 1
        return objective(weights)

    def evaluate_gradient(weights):
        counts["gradient"] += 1
        return gradient_and_state(weights)

    def apply_hessian(direction):
        counts["hvp"] += 1
        return hessian_vector_product(direction, state)

    weights = np.array(initial_weights, dtype=float, copy=True)
    value = evaluate_objective(weights)
    gradient, state = evaluate_gradient(weights)
    gradient_norm = np.linalg.norm(gradient)
    tolerance = gradient_atol + gradient_rtol * gradient_norm

    def history_row(step_size):
        return {
            "iteration": len(history),
            "objective": value,
            "gradient_norm": gradient_norm,
            "step_size": step_size,
            "elapsed_seconds": perf_counter() - start,
            "counts": counts.copy(),
        }

    history = []
    history.append(history_row(step_size=None))
    status = "max_outer_iterations"

    for iteration in range(max_outer_iterations + 1):
        if not np.isfinite(value) or not np.isfinite(gradient_norm):
            status = "nonfinite_objective_or_gradient"
            break
        if gradient_norm <= tolerance:
            status = "converged"
            break
        if iteration == max_outer_iterations:
            break

        # State stays fixed while CG solves the current Newton system.
        direction, cg_iterations = conjugate_gradient(
            apply_hessian, -gradient, max_cg_iterations, cg_rtol
        )
        counts["cg_iterations"] += cg_iterations

        slope = inner_product(gradient, direction)
        if not np.isfinite(slope) or slope >= 0:
            # Fall back to steepest descent if CG gives an unusable direction.
            direction = -gradient
            slope = -inner_product(gradient, gradient)

        accepted = armijo_backtracking(
            evaluate_objective, weights, direction, value, slope
        )
        if accepted is None:
            status = "line_search_failed"
            break

        weights, value, alpha = accepted
        gradient, state = evaluate_gradient(weights)
        gradient_norm = np.linalg.norm(gradient)
        history.append(history_row(step_size=alpha))

    return weights, status, history, counts