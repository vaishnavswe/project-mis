
import numpy as np


def softmax(scores):
    # Subtract the maximum score for numerical stability
    shifted_scores = scores - np.max(
        scores, axis=1, keepdims=True
    )

    exp_scores = np.exp(shifted_scores)

    probabilities = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    return probabilities


def one_hot_encode(y, num_classes):
    Y = np.zeros((len(y), num_classes))

    Y[np.arange(len(y)), y] = 1.0

    return Y

def softmax_objective(
    X, Y, W, regularization_strength_lambda
):
    scores = X @ W

    # Numerically stable log-sum-exp
    max_scores = np.max(
        scores, axis=1, keepdims=True
    )

    shifted_scores = scores - max_scores

    log_sum_exp = (
        max_scores[:, 0]
        + np.log(
            np.sum(np.exp(shifted_scores), axis=1)
        )
    )

    # Data loss
    losses = log_sum_exp - np.sum(
        Y * scores, axis=1
    )

    # Regularization excludes bias
    feature_weights = W[:-1, :]

    penalty = (
        0.5 * regularization_strength_lambda
        * np.sum(feature_weights**2)
    )

    return np.sum(losses) + penalty

def softmax_gradient_and_curvature(
    X, Y, W, regularization_strength_lambda
):
    # Scores
    scores = X @ W

    # Softmax probabilities
    probabilities = softmax(scores)

    # Exclude bias from regularization
    regularized_weights = W.copy()
    regularized_weights[-1, :] = 0.0

    # Gradient
    gradient = X.T @ (probabilities - Y)

    gradient += (
        regularization_strength_lambda
        * regularized_weights
    )

    return gradient, probabilities

def softmax_hessian_vector_product(
    X, V, probabilities,
    regularization_strength_lambda
):
    # Directional score changes
    A = X @ V

    # Weighted sum for each sample
    weighted_sum = np.sum(
        probabilities * A,
        axis=1,
        keepdims=True
    )

    # Softmax Hessian action
    R = probabilities * (A - weighted_sum)

    # Hessian-vector product
    hvp = X.T @ R

    # Exclude bias from regularization
    regularized_direction = V.copy()
    regularized_direction[-1, :] = 0.0

    hvp += (
        regularization_strength_lambda
        * regularized_direction
    )

    return hvp
def project_gauge(W):
    return W - np.mean(
        W, axis=1, keepdims=True
    )