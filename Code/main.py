import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from newton_cg import newton_cg_optimize
from softmax import (
    softmax,
    one_hot_encode,
    softmax_objective,
    softmax_gradient_and_curvature,
    softmax_hessian_vector_product,
    project_gauge
)
from datasets import (
    prepare_binary_digits,
    prepare_breast_cancer,
    prepare_multiclass_digits,
    prepare_wine
)


def main():
    print("\n========== Digits 0 vs. 1 ==========")
    X_train, y_train, X_test, y_test = prepare_binary_digits()
    run_binary_sigmoid_comparison(X_train, y_train, X_test, y_test)
    train_binary_arctan(X_train, y_train, X_test, y_test)

    print("\n========== Breast Cancer ==========")
    X_train, y_train, X_test, y_test = prepare_breast_cancer()
    run_binary_sigmoid_comparison(X_train, y_train, X_test, y_test)
    train_binary_arctan(X_train, y_train, X_test, y_test)

    print("\n========== Multiclass Digits ==========")
    X_train, y_train, X_test, y_test = prepare_multiclass_digits()
    run_multiclass_softmax_comparison(X_train, y_train, X_test, y_test)

    print("\n========== Wine ==========")
    X_train, y_train, X_test, y_test = prepare_wine()
    run_multiclass_softmax_comparison(X_train, y_train, X_test, y_test)


def run_binary_sigmoid_comparison(
    X_train, y_train, X_test, y_test, regularization_strength_lambda=1.0
):
    project_fit = train_binary_sigmoid(
        X_train, y_train, X_test, y_test, regularization_strength_lambda
    )
    fitted_weights = {"Project Newton-CG": project_fit["weights"]}

    # im matching the summed E_LR(w), so sklearn's 1 / C is our lambda.
    sklearn_regularization_C = 1.0 / regularization_strength_lambda
    for solver in ("newton-cg", "saga"):
        baseline = fit_sklearn_logistic_regression(
            X_train, y_train, solver, sklearn_regularization_C
        )
        # im putting b at the end so w matches our augmented x_n.
        fitted_weights[f"scikit-learn {solver}"] = np.concatenate(
            (baseline.coef_[0], baseline.intercept_)
        )

    comparison = {}
    for solver_name, weights in fitted_weights.items():
        comparison[solver_name] = binary_sigmoid_metrics(
            X_train, y_train, X_test, y_test, weights, regularization_strength_lambda
        )
    print_solver_comparison(
        "Standard Sigmoid", comparison,
        regularization_strength_lambda, sklearn_regularization_C
    )
    return comparison


def binary_sigmoid_metrics(
    X_train, y_train, X_test, y_test, weights, regularization_strength_lambda
):
    # im evaluating every w with the same training objective E_LR(w) and gradient g.
    training_objective = binary_objective(
        X_train, y_train, weights, regularization_strength_lambda
    )
    gradient, _ = binary_gradient_and_curvature(
        X_train, y_train, weights, regularization_strength_lambda
    )
    # im averaging log(1 + exp(u_n)) - y_n * u_n over the test examples.
    test_log_loss = binary_objective(X_test, y_test, weights, 0.0) / len(y_test)
    test_probabilities = sigmoid(X_test @ weights)  # entry n is z_n on the test set
    test_predictions = test_probabilities >= 0.5

    return {
        "training_objective": training_objective,
        "gradient_norm": np.linalg.norm(gradient),  # Euclidean norm of g
        "test_log_loss": test_log_loss,
        "test_accuracy": np.mean(test_predictions == y_test),
    }


def run_multiclass_softmax_comparison(
    X_train, y_train, X_test, y_test, regularization_strength_lambda=1.0
):
    project_fit = train_multiclass_softmax(
        X_train, y_train, X_test, y_test, regularization_strength_lambda
    )
    fitted_weights = {"Project Newton-CG": project_fit["weights"]}
    num_classes = project_fit["weights"].shape[1]
    Y_train = one_hot_encode(y_train, num_classes)  # Y[n, k] is y_nk on the train set.
    Y_test = one_hot_encode(y_test, num_classes)  # Same class columns on the test set.

    # im matching the summed E_MC-LR(W), so sklearn's 1 / C is still our lambda.
    sklearn_regularization_C = 1.0 / regularization_strength_lambda
    for solver in ("newton-cg", "saga"):
        # im using one SAGA tolerance for both datasets after Digits hit the cap at 1e-8.
        tolerance = 1.0e-7 if solver == "saga" else 1.0e-8
        baseline = fit_sklearn_logistic_regression(
            X_train, y_train, solver, sklearn_regularization_C, tolerance=tolerance
        )
        # im putting each class k in column k of W and its b_k in the last row.
        W = np.vstack((baseline.coef_.T, baseline.intercept_))
        fitted_weights[f"scikit-learn {solver}"] = project_gauge(W)  # W @ e = 0

    comparison = {}
    for solver_name, W in fitted_weights.items():
        comparison[solver_name] = multiclass_softmax_metrics(
            X_train, Y_train, X_test, Y_test, W, regularization_strength_lambda
        )
    print_solver_comparison(
        "Standard Softmax", comparison,
        regularization_strength_lambda, sklearn_regularization_C
    )
    return comparison


def multiclass_softmax_metrics(
    X_train, Y_train, X_test, Y_test, W, regularization_strength_lambda
):
    # im measuring the same E_MC-LR(W) for all three fits.
    training_objective = softmax_objective(
        X_train, Y_train, W, regularization_strength_lambda
    )
    gradient, _ = softmax_gradient_and_curvature(
        X_train, Y_train, W, regularization_strength_lambda
    )
    # im measuring G(W) along directions that satisfy the gauge W @ e = 0.
    gradient_norm = np.linalg.norm(project_gauge(gradient), ord="fro")

    # im averaging the softmax loss over test rows with lambda set to zero.
    test_log_loss = softmax_objective(X_test, Y_test, W, 0.0) / len(Y_test)
    test_probabilities = softmax(X_test @ W)  # Entry (n, k) is z_nk on the test set.
    test_predictions = np.argmax(test_probabilities, axis=1)

    return {
        "training_objective": training_objective,
        "gradient_norm": gradient_norm,
        "test_log_loss": test_log_loss,
        "test_accuracy": np.mean(test_predictions == np.argmax(Y_test, axis=1)),
    }


def fit_sklearn_logistic_regression(
    X_train, y_train, solver, sklearn_regularization_C, *, tolerance=1.0e-8
):
    baseline = LogisticRegression(
        solver=solver,
        C=sklearn_regularization_C,
        fit_intercept=True,
        tol=tolerance,
        max_iter=20000,
        random_state=42,
    )
    # sklearn fits b itself, so im leaving out the last column of ones.
    baseline.fit(X_train[:, :-1], y_train)
    return baseline


def print_solver_comparison(
    model_name, comparison, regularization_strength_lambda, sklearn_regularization_C
):
    print(f"\n===== {model_name} Solver Comparison =====")
    print(f"lambda = {regularization_strength_lambda:g}, C = {sklearn_regularization_C:g}")
    print(
        f"{'Solver':<23} {'Train objective':>15} {'Gradient norm':>14} "
        f"{'Test log loss':>14} {'Test accuracy':>14}"
    )
    for solver_name, metrics in comparison.items():
        print(
            f"{solver_name:<23} {metrics['training_objective']:>15.9f} "
            f"{metrics['gradient_norm']:>14.3e} {metrics['test_log_loss']:>14.9f} "
            f"{metrics['test_accuracy']:>14.2%}"
        )


def run_newton_cg(objective, gradient_and_state, hvp, initial_weights):
    weights, status, history, counts = newton_cg_optimize(
        objective, gradient_and_state, hvp, initial_weights
    )
    return {
        "weights": weights,
        "status": status,
        "converged": status == "converged",
        "history": history,
        "outer_iterations": len(history) - 1,
        "cg_iterations": counts["cg_iterations"],
        "hvp_calls": counts["hvp"],
        "objective_calls": counts["objective"],
        "gradient_calls": counts["gradient"],
    }


def sigmoid(scores):
    probabilities = np.empty_like(scores, dtype=float)
    nonnegative_scores = scores >= 0

    # Each entry is z_i = sigmoid(u_i). I split by sign to avoid overflow.
    probabilities[nonnegative_scores] = (
        1.0 / (1.0 + np.exp(-scores[nonnegative_scores]))
    )
    exp_scores = np.exp(scores[~nonnegative_scores])
    probabilities[~nonnegative_scores] = exp_scores / (1.0 + exp_scores)

    return probabilities

def binary_objective(X, y, weights, regularization_strength_lambda):
    scores = X @ weights  # entry n is u_n = w^T x_n, with the bias included

    # entry n is log(1 + exp(u_n)) - y_n * u_n
    losses = np.logaddexp(0.0, scores) - y * scores

    feature_weights = weights[:-1]  # leave out the last weight, b
    # (lambda / 2) * w^T C w, where C excludes the bias
    penalty = 0.5 * regularization_strength_lambda * (feature_weights @ feature_weights)

    return losses.sum() + penalty  # E_LR(w)

def binary_gradient_and_curvature(X, y, weights, regularization_strength_lambda):
    scores = X @ weights  # scores[n] is u_n = w^T x_n
    probabilities = sigmoid(scores)  # probabilities[n] is z_n
    curvature = probabilities * (1.0 - probabilities)  # curvature[n] is R_nn

    regularized_weights = weights.copy()
    regularized_weights[-1] = 0.0  # Cw zeroes out the bias

    # Sum x_n * (z_n - y_n) across all training examples.
    gradient = X.T @ (probabilities - y)
    gradient += regularization_strength_lambda * regularized_weights  # add lambda * Cw
    return gradient, curvature


def binary_hessian_vector_product(X, direction, curvature, regularization_strength_lambda):
    score_changes = X @ direction  # entry n is x_n^T v

    # Sum x_n * R_nn * (x_n^T v) across all training examples.
    hessian_vector_product = X.T @ (curvature * score_changes)

    regularized_direction = direction.copy()
    regularized_direction[-1] = 0.0  # Cv zeroes out the bias entry of v

    hessian_vector_product += regularization_strength_lambda * regularized_direction
    return hessian_vector_product  # Hv


def arctan_activation(scores):
    return 0.5 + np.arctan(scores) / np.pi


def arctan_curvature(scores):
    return 1.0 / (np.pi * (1.0 + scores**2))


def arctan_phi_star(scores):
    """Integrate from zero; the draft's integral from negative infinity diverges."""
    return (
        scores / 2.0
        + (scores * np.arctan(scores) - 0.5 * np.log1p(scores**2)) / np.pi
    )


def arctan_objective(X, y, weights, regularization_strength_lambda):
    scores = X @ weights
    losses = arctan_phi_star(scores) - y * scores

    feature_weights = weights[:-1]
    penalty = 0.5 * regularization_strength_lambda * (feature_weights @ feature_weights)
    return losses.sum() + penalty


def arctan_gradient_and_curvature(X, y, weights, regularization_strength_lambda):
    scores = X @ weights
    activation = arctan_activation(scores)
    curvature = arctan_curvature(scores)

    regularized_weights = weights.copy()
    regularized_weights[-1] = 0.0

    gradient = X.T @ (activation - y)
    gradient += regularization_strength_lambda * regularized_weights
    return gradient, curvature


def arctan_hessian_vector_product(
    X, direction, curvature, regularization_strength_lambda
):
    score_changes = X @ direction
    hessian_vector_product = X.T @ (curvature * score_changes)

    regularized_direction = direction.copy()
    regularized_direction[-1] = 0.0

    hessian_vector_product += regularization_strength_lambda * regularized_direction
    return hessian_vector_product

def train_binary_sigmoid(
    X_train, y_train, X_test, y_test,
    regularization_strength_lambda=1.0
):
    # Initialize weights
    w0 = np.zeros(X_train.shape[1])

    # Define objective function
    def objective(w):
        return binary_objective(
            X_train,
            y_train,
            w,
            regularization_strength_lambda
        )

    # Define gradient and curvature
    def gradient_and_curvature(w):
        return binary_gradient_and_curvature(
            X_train,
            y_train,
            w,
            regularization_strength_lambda
        )

    # Define Hessian-vector product
    def hvp(v, curvature):
        return binary_hessian_vector_product(
            X_train,
            v,
            curvature,
            regularization_strength_lambda
        )

    # Train using Newton-CG
    start_time = time.perf_counter()

    result = run_newton_cg(
        objective,
        gradient_and_curvature,
        hvp,
        w0
    )

    elapsed_time = time.perf_counter() - start_time

    # Get optimized weights
    w = result["weights"]

    # Training predictions
    train_probabilities = sigmoid(X_train @ w)
    train_predictions = (
        train_probabilities >= 0.5
    ).astype(int)

    # Test predictions
    test_probabilities = sigmoid(X_test @ w)
    test_predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    # Calculate accuracy
    train_accuracy = np.mean(
        train_predictions == y_train
    )

    test_accuracy = np.mean(
        test_predictions == y_test
    )

    # Print results
    print("\n===== Binary Sigmoid Newton-CG =====")

    print("Status:", result["status"])
    print("Converged:", result["converged"])

    print(
        "Initial objective:",
        result["history"][0]["objective"]
    )

    print(
        "Final objective:",
        result["history"][-1]["objective"]
    )

    print(
        "Final gradient norm:",
        result["history"][-1]["gradient_norm"]
    )

    print("Training accuracy:", train_accuracy)
    print("Test accuracy:", test_accuracy)

    print("Outer iterations:", result["outer_iterations"])
    print("CG iterations:", result["cg_iterations"])
    print("HVP calls:", result["hvp_calls"])
    print("Objective calls:", result["objective_calls"])
    print("Gradient calls:", result["gradient_calls"])

    print(f"Runtime: {elapsed_time:.6f} seconds")

    result["train_accuracy"] = train_accuracy
    result["test_accuracy"] = test_accuracy
    result["runtime"] = elapsed_time

    return result

def train_binary_arctan(
    X_train, y_train, X_test, y_test,
    regularization_strength_lambda=1.0
):
    # Initialize weights
    w0 = np.zeros(X_train.shape[1])

    # Objective function
    def objective(w):
        return arctan_objective(
            X_train,
            y_train,
            w,
            regularization_strength_lambda
        )

    # Gradient and curvature
    def gradient_and_curvature(w):
        return arctan_gradient_and_curvature(
            X_train,
            y_train,
            w,
            regularization_strength_lambda
        )

    # Hessian-vector product
    def hvp(v, curvature):
        return arctan_hessian_vector_product(
            X_train,
            v,
            curvature,
            regularization_strength_lambda
        )

    # Train using Newton-CG
    start_time = time.perf_counter()

    result = run_newton_cg(
        objective,
        gradient_and_curvature,
        hvp,
        w0
    )

    elapsed_time = time.perf_counter() - start_time

    # Optimized weights
    w = result["weights"]

    # Predictions
    train_probabilities = arctan_activation(X_train @ w)
    test_probabilities = arctan_activation(X_test @ w)

    train_predictions = (
        train_probabilities >= 0.5
    ).astype(int)

    test_predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    # Accuracy
    train_accuracy = np.mean(
        train_predictions == y_train
    )

    test_accuracy = np.mean(
        test_predictions == y_test
    )

    # Print results
    print("\n===== Binary Arctan Newton-CG =====")

    print("Status:", result["status"])
    print("Converged:", result["converged"])

    print(
        "Initial objective:",
        result["history"][0]["objective"]
    )

    print(
        "Final objective:",
        result["history"][-1]["objective"]
    )

    print(
        "Final gradient norm:",
        result["history"][-1]["gradient_norm"]
    )

    print("Training accuracy:", train_accuracy)
    print("Test accuracy:", test_accuracy)

    print("Outer iterations:", result["outer_iterations"])
    print("CG iterations:", result["cg_iterations"])
    print("HVP calls:", result["hvp_calls"])
    print("Objective calls:", result["objective_calls"])
    print("Gradient calls:", result["gradient_calls"])

    print(f"Runtime: {elapsed_time:.6f} seconds")

    result["train_accuracy"] = train_accuracy
    result["test_accuracy"] = test_accuracy
    result["runtime"] = elapsed_time

    return result

def train_multiclass_softmax(
    X_train, y_train, X_test, y_test,
    regularization_strength_lambda=1.0
):
    # Number of classes
    num_classes = len(np.unique(y_train))

    # One-hot encoding
    Y_train = one_hot_encode(
        y_train, num_classes
    )

    # Initialize weight matrix
    W0 = np.zeros(
        (X_train.shape[1], num_classes)
    )

    # Objective function
    def objective(W):
        return softmax_objective(
            X_train,
            Y_train,
            W,
            regularization_strength_lambda
        )

    # Gradient and curvature
    def gradient_and_curvature(W):
        gradient, probabilities = (
            softmax_gradient_and_curvature(
                X_train,
                Y_train,
                W,
                regularization_strength_lambda
            )
        )

        return project_gauge(gradient), probabilities

    # Hessian-vector product
    def hvp(V, probabilities):
        V = project_gauge(V)

        product = softmax_hessian_vector_product(
            X_train,
            V,
            probabilities,
            regularization_strength_lambda
        )

        return project_gauge(product)

    # Train using Newton-CG
    start_time = time.perf_counter()

    result = run_newton_cg(
        objective,
        gradient_and_curvature,
        hvp,
        W0
    )

    elapsed_time = time.perf_counter() - start_time

    # Optimized weight matrix
    W = project_gauge(result["weights"])

    result["weights"] = W

    # Training probabilities
    train_probabilities = softmax(X_train @ W)

    # Test probabilities
    test_probabilities = softmax(X_test @ W)

    # Predictions
    train_predictions = np.argmax(
        train_probabilities, axis=1
    )

    test_predictions = np.argmax(
        test_probabilities, axis=1
    )

    # Accuracy
    train_accuracy = np.mean(
        train_predictions == y_train
    )

    test_accuracy = np.mean(
        test_predictions == y_test
    )

    # Print results
    print("\n===== Multiclass Softmax Newton-CG =====")

    print("Status:", result["status"])
    print("Converged:", result["converged"])
    print("Weight shape:", W.shape)

    print(
        "Initial objective:",
        result["history"][0]["objective"]
    )

    print(
        "Final objective:",
        result["history"][-1]["objective"]
    )

    print(
        "Final gradient norm:",
        result["history"][-1]["gradient_norm"]
    )

    print("Training accuracy:", train_accuracy)
    print("Test accuracy:", test_accuracy)

    print("Outer iterations:", result["outer_iterations"])
    print("CG iterations:", result["cg_iterations"])
    print("HVP calls:", result["hvp_calls"])
    print("Objective calls:", result["objective_calls"])
    print("Gradient calls:", result["gradient_calls"])

    print(
        "Gauge constraint error:",
        np.max(np.abs(W.sum(axis=1)))
    )

    print(f"Runtime: {elapsed_time:.6f} seconds")

    result["train_accuracy"] = train_accuracy
    result["test_accuracy"] = test_accuracy
    result["runtime"] = elapsed_time

    return result

if __name__ == "__main__":
    main()
