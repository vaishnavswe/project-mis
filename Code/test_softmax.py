
import unittest
import numpy as np

from softmax import (
    softmax,
    one_hot_encode,
    softmax_objective,
    softmax_gradient_and_curvature,
    softmax_hessian_vector_product,
    project_gauge
)


class TestSoftmax(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        self.X = rng.normal(size=(8, 4))
        self.X[:, -1] = 1.0

        self.y = np.array([0, 1, 2, 0, 1, 2, 1, 0])
        self.Y = one_hot_encode(self.y, 3)

        self.W = rng.normal(size=(4, 3))
        self.V = rng.normal(size=(4, 3))

        self.lam = 1.0
        self.eps = 1e-5

    # Test 1: Probability normalization
    def test_probabilities_sum_to_one(self):
        probabilities = softmax(self.X @ self.W)

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(self.X.shape[0]),
            atol=1e-12
        )

        self.assertTrue(np.all(probabilities > 0))

    # Test 2: Numerical stability
    def test_numerical_stability(self):
        scores = np.array([
            [1000.0, 1001.0, 1002.0],
            [-1000.0, -1001.0, -1002.0]
        ])

        with np.errstate(over="raise", invalid="raise"):
            probabilities = softmax(scores)

        self.assertTrue(
            np.all(np.isfinite(probabilities))
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(2)
        )

    def test_objective_preserves_loss_for_large_tied_scores(self):
        X = np.ones((1, 1))
        Y = np.array([[1.0, 0.0, 0.0]])
        W = np.array([[1e16, 1e16, -2e16]])

        self.assertAlmostEqual(softmax_objective(X, Y, W, 0.0), np.log(2.0))

    # Test 3: One-hot encoding
    def test_one_hot_encoding(self):
        y = np.array([0, 2, 1])

        expected = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0]
        ])

        np.testing.assert_array_equal(
            one_hot_encode(y, 3),
            expected
        )

    # Test 4: Initial objective
    def test_initial_objective(self):
        W0 = np.zeros_like(self.W)

        actual = softmax_objective(
            self.X, self.Y, W0, self.lam
        )

        expected = len(self.y) * np.log(3)

        self.assertAlmostEqual(actual, expected)

    # Test 5: Gradient finite difference
    def test_gradient_matches_finite_difference(self):
        gradient, _ = softmax_gradient_and_curvature(
            self.X, self.Y, self.W, self.lam
        )

        numerical_gradient = np.zeros_like(self.W)

        for i in range(self.W.shape[0]):
            for j in range(self.W.shape[1]):

                W_plus = self.W.copy()
                W_minus = self.W.copy()

                W_plus[i, j] += self.eps
                W_minus[i, j] -= self.eps

                loss_plus = softmax_objective(
                    self.X, self.Y, W_plus, self.lam
                )

                loss_minus = softmax_objective(
                    self.X, self.Y, W_minus, self.lam
                )

                numerical_gradient[i, j] = (
                    loss_plus - loss_minus
                ) / (2 * self.eps)

        np.testing.assert_allclose(
            gradient,
            numerical_gradient,
            rtol=1e-5,
            atol=1e-6
        )

    # Test 6: HVP finite difference
    def test_hvp_matches_finite_difference(self):
        _, probabilities = softmax_gradient_and_curvature(
            self.X, self.Y, self.W, self.lam
        )

        analytical_hvp = softmax_hessian_vector_product(
            self.X,
            self.V,
            probabilities,
            self.lam
        )

        gradient_plus, _ = softmax_gradient_and_curvature(
            self.X,
            self.Y,
            self.W + self.eps * self.V,
            self.lam
        )

        gradient_minus, _ = softmax_gradient_and_curvature(
            self.X,
            self.Y,
            self.W - self.eps * self.V,
            self.lam
        )

        numerical_hvp = (
            gradient_plus - gradient_minus
        ) / (2 * self.eps)

        np.testing.assert_allclose(
            analytical_hvp,
            numerical_hvp,
            rtol=1e-5,
            atol=1e-6
        )

    # Test 7: Positive semidefinite Hessian
    def test_hessian_positive_semidefinite(self):
        _, probabilities = softmax_gradient_and_curvature(
            self.X, self.Y, self.W, self.lam
        )

        hvp = softmax_hessian_vector_product(
            self.X,
            self.V,
            probabilities,
            self.lam
        )

        quadratic_form = np.sum(self.V * hvp)

        self.assertGreaterEqual(
            quadratic_form, -1e-10
        )

    # Test 8: Gauge projection
    def test_gauge_projection(self):
        projected_W = project_gauge(self.W)

        np.testing.assert_allclose(
            projected_W.sum(axis=1),
            np.zeros(self.W.shape[0]),
            atol=1e-12
        )

    # Test 9: Gauge invariance
    def test_gauge_invariance(self):
        original_probabilities = softmax(
            self.X @ self.W
        )

        projected_probabilities = softmax(
            self.X @ project_gauge(self.W)
        )

        np.testing.assert_allclose(
            original_probabilities,
            projected_probabilities,
            atol=1e-12
        )

    # Test 10: Bias regularization
    def test_bias_not_regularized(self):
        W = np.zeros_like(self.W)

        W[-1, :] = np.array([2.0, 3.0, 4.0])

        regularized_loss = softmax_objective(
            self.X, self.Y, W, self.lam
        )

        unregularized_loss = softmax_objective(
            self.X, self.Y, W, 0.0
        )

        self.assertAlmostEqual(
            regularized_loss,
            unregularized_loss
        )


if __name__ == "__main__":
    unittest.main()
