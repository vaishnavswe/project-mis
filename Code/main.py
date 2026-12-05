import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from newton_cg import newton_cg_optimize

def main():
    digit_pixels, digit_labels = load_digits(return_X_y=True)

    is_zero_or_one = (digit_labels == 0) | (digit_labels == 1)
    binary_pixels = digit_pixels[is_zero_or_one]
    binary_labels = digit_labels[is_zero_or_one]

    # im stratifying so both splits have similar proportions of 0s and 1s.
    training_pixels, test_pixels, y_train, y_test = train_test_split(
        binary_pixels,
        binary_labels,
        test_size=0.20,
        random_state=42,
        stratify=binary_labels,
    )

    # y_train[i] is the y_i for training picture i.
    # y_test[i] is the y_i for test picture i.

    # im fitting on the training pixels so the test data doesn't influence the scaling.
    scaler = StandardScaler()
    scaled_training_pixels = scaler.fit_transform(training_pixels) # x_i
    scaled_test_pixels = scaler.transform(test_pixels) # x_i for test data

    # im adding the ones after scaling so the last column can act as the bias.
    X_train = np.column_stack( # x_i with the bias entry
        (scaled_training_pixels, np.ones(scaled_training_pixels.shape[0])) 
    )
    X_test = np.column_stack( # x_i with the bias entry for test data
        (scaled_test_pixels, np.ones(scaled_test_pixels.shape[0]))
    )

    # im checking that the last entry of every x_i is 1 so it contributes 1 * b.
    bias_columns_are_ones = (
        np.all(X_train[:, -1] == 1) and np.all(X_test[:, -1] == 1)
    )

    print("Training:", X_train.shape, y_train.shape)
    print("Test:", X_test.shape, y_test.shape)
    print("Bias columns are all ones:", bias_columns_are_ones)

    run_binary_sigmoid_experiment_part_3_1(X_train, y_train, X_test, y_test)
    run_binary_arctan_experiment(X_train, y_train, X_test, y_test)
    
def run_binary_sigmoid_experiment_part_3_1(X_train, y_train, X_test, y_test):

    lam = 1.0
    initial_weights = np.zeros(X_train.shape[1])

    weights, status, history, counts = newton_cg_optimize(
        objective=lambda w: binary_objective(X_train, y_train, w, lam),
        gradient_and_state=lambda w: binary_gradient_and_curvature(
            X_train, y_train, w, lam
        ),
        hessian_vector_product=lambda v, curvature: binary_hessian_vector_product(
            X_train, v, curvature, lam
        ),
        initial_weights=initial_weights,
    )

    print("\nSigmoid training with Newton–CG")
    print("Solver status:", status)
    print("Accepted Newton steps:", len(history) - 1)
    print(f"Initial objective: {history[0]['objective']:.6f}")
    print(f"Final objective: {history[-1]['objective']:.6f}")
    print(f"Final gradient norm: {history[-1]['gradient_norm']:.3e}")
    print("Work counts:", counts)

    predictions = (X_test @ weights >= 0).astype(int)
    print(f"Held-out accuracy: {np.mean(predictions == y_test):.2%}")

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

def run_binary_arctan_experiment(X_train, y_train, X_test, y_test):
    lam = 1.0
    initial_weights = np.zeros(X_train.shape[1])

    weights, status, history, counts = newton_cg_optimize(
        objective=lambda w: arctan_objective(X_train, y_train, w, lam),
        gradient_and_state=lambda w: arctan_gradient_and_curvature(
            X_train, y_train, w, lam
        ),
        hessian_vector_product=lambda v, curvature: arctan_hessian_vector_product(
            X_train, v, curvature, lam
        ),
        initial_weights=initial_weights,
    )

    predictions = (X_test @ weights >= 0).astype(int)

    print("\nArctan training with Newton–CG")
    print("Solver status:", status)
    print("Accepted Newton steps:", len(history) - 1)
    print(f"Initial objective: {history[0]['objective']:.6f}")
    print(f"Final objective: {history[-1]['objective']:.6f}")
    print(f"Final gradient norm: {history[-1]['gradient_norm']:.3e}")
    print("Work counts:", counts)
    print(f"Held-out accuracy: {np.mean(predictions == y_test):.2%}")

if __name__ == "__main__":
    main()