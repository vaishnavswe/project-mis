import numpy as np
from optimizer import newton_cg
import time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

    # Experiment 1: Binary Digits
    print("\n========== Binary Digits ==========")

    X_train, y_train, X_test, y_test = (
        prepare_binary_digits()
    )

    run_binary_sigmoid_experiment_part_3_1(
        X_train, y_train
    )

    digits_sigmoid_result = train_binary_sigmoid(
        X_train, y_train, X_test, y_test
    )

    digits_arctan_result = train_binary_arctan(
        X_train, y_train, X_test, y_test
    )

    # Experiment 2: Breast Cancer
    print("\n========== Breast Cancer ==========")

    X_train, y_train, X_test, y_test = (
        prepare_breast_cancer()
    )

    cancer_sigmoid_result = train_binary_sigmoid(
        X_train, y_train, X_test, y_test
    )

    cancer_arctan_result = train_binary_arctan(
        X_train, y_train, X_test, y_test
    )

    # Experiment 3: Multiclass Digits
    print("\n========== Multiclass Digits ==========")

    X_train, y_train, X_test, y_test = (
        prepare_multiclass_digits()
    )

    digits_softmax_result = train_multiclass_softmax(
        X_train, y_train, X_test, y_test
    )

    # Experiment 4: Wine
    print("\n========== Wine ==========")

    X_train, y_train, X_test, y_test = (
        prepare_wine()
    )

    wine_softmax_result = train_multiclass_softmax(
        X_train, y_train, X_test, y_test
    )


def run_binary_sigmoid_experiment_part_3_1(X_train, y_train):

    weights = np.zeros(X_train.shape[1])  # w starts at zero, including b
    regularization_strength_lambda = 1.0  # lambda for this first check

    training_scores = X_train @ weights  # entry i is u_i
    training_probabilities = sigmoid(training_scores)  # entry i is z_i
    initial_objective = binary_objective(
        X_train, y_train, weights, regularization_strength_lambda
    )  # E(w) at the starting weights

    assert np.allclose(training_probabilities, 0.5)
    assert np.isclose(initial_objective, len(y_train) * np.log(2))

    print("First five probabilities:", training_probabilities[:5])
    print(f"Initial objective: {initial_objective:.4f}")

    print()

    gradient, curvature = binary_gradient_and_curvature(
        X_train, y_train, weights, regularization_strength_lambda
    )

    # im testing v with a 1 only in the bias entry, so Xv is all ones.
    test_direction = np.zeros_like(weights)
    test_direction[-1] = 1.0

    test_product = binary_hessian_vector_product(
        X_train, test_direction, curvature, regularization_strength_lambda
    )

    assert gradient.shape == weights.shape
    assert np.allclose(curvature, 0.25)
    assert np.isclose(test_product[-1], len(y_train) * 0.25)

    print("Gradient shape:", gradient.shape)
    print("First five curvature values:", curvature[:5])
    print(f"Bias entry of Hv: {test_product[-1]:.1f}")

    # we are checking if the penalty term is correct and gives the expected value. 
    # The penalty is (lambda / 2) * w^T C w, where C is the identity matrix with the last row and column 
    # zeroed out. This means that the bias term does not contribute to the penalty. In this case, we are 
    # setting one feature weight to 2, so the penalty should be nonzero and equal to 
    # (lambda / 2) * 2^2 = lambda * 2.0.
    weights_for_penalty_check = weights.copy()
    weights_for_penalty_check[0] = 2.0

    weights_with_new_bias = weights_for_penalty_check.copy()
    weights_with_new_bias[-1] = 3.0  # only b changes

    for test_weights in (weights_for_penalty_check, weights_with_new_bias):
        regularized_objective = binary_objective(
            X_train, y_train, test_weights, regularization_strength_lambda
        )
        data_loss = binary_objective(X_train, y_train, test_weights, 0.0)

        # im subtracting the data loss to get just (lambda / 2) * 2^2.
        assert np.isclose(
            regularized_objective - data_loss,
            2.0 * regularization_strength_lambda,
        )

    print("Bias penalty check passed.")

    # These two rows give scores u_0 = -1000 and u_1 = 1000.
    extreme_X = np.array([[-1000.0, 1.0], [1000.0, 1.0]])
    extreme_weights = np.array([1.0, 0.0])
    extreme_y = np.array([1, 0])  # both labels oppose the predicted class

    with np.errstate(over="raise", invalid="raise"):
        extreme_probabilities = sigmoid(extreme_X @ extreme_weights)
        extreme_objective = binary_objective(
            extreme_X, extreme_y, extreme_weights, 0.0
        )

    assert np.allclose(extreme_probabilities, [0.0, 1.0])
    assert np.isclose(extreme_objective, 2000.0)

    print(f"Extreme-score objective: {extreme_objective:.1f}")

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

    result = newton_cg(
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

    result = newton_cg(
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

def prepare_multiclass_digits():
    # Load all ten digit classes
    X, y = load_digits(return_X_y=True)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Standardization
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Add bias column
    X_train = np.column_stack(
        (X_train, np.ones(X_train.shape[0]))
    )

    X_test = np.column_stack(
        (X_test, np.ones(X_test.shape[0]))
    )

    print("\n===== Multiclass Digits Dataset =====")
    print("Training:", X_train.shape, y_train.shape)
    print("Test:", X_test.shape, y_test.shape)
    print("Classes:", np.unique(y_train))

    return X_train, y_train, X_test, y_test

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

    result = newton_cg(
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