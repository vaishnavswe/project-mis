import unittest

import numpy as np

from main import (
    arctan_gradient_and_curvature,
    arctan_hessian_vector_product,
    arctan_objective,
)


class TestArctan(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [0.5, -1.0, 1.0],
            [1.5, 0.3, 1.0],
            [-0.8, 0.7, 1.0],
        ])
        self.y = np.array([0.0, 1.0, 1.0])
        self.weights = np.array([0.2, -0.4, 0.1])
        self.regularization = 0.7
        self.eps = 1e-5

        direction = np.array([1.0, -2.0, 0.5])
        self.direction = direction / np.linalg.norm(direction)
        self.weights_plus = self.weights + self.eps * self.direction
        self.weights_minus = self.weights - self.eps * self.direction

    def test_gradient_matches_finite_difference(self):
        gradient, _ = arctan_gradient_and_curvature(
            self.X, self.y, self.weights, self.regularization
        )
        loss_plus = arctan_objective(
            self.X, self.y, self.weights_plus, self.regularization
        )
        loss_minus = arctan_objective(
            self.X, self.y, self.weights_minus, self.regularization
        )
        numerical_slope = (loss_plus - loss_minus) / (2 * self.eps)

        np.testing.assert_allclose(
            gradient @ self.direction, numerical_slope, rtol=1e-5, atol=1e-6
        )

    def test_hessian_vector_product_matches_finite_difference(self):
        _, curvature = arctan_gradient_and_curvature(
            self.X, self.y, self.weights, self.regularization
        )
        gradient_plus, _ = arctan_gradient_and_curvature(
            self.X, self.y, self.weights_plus, self.regularization
        )
        gradient_minus, _ = arctan_gradient_and_curvature(
            self.X, self.y, self.weights_minus, self.regularization
        )
        numerical_hvp = (gradient_plus - gradient_minus) / (2 * self.eps)
        hvp = arctan_hessian_vector_product(
            self.X, self.direction, curvature, self.regularization
        )

        np.testing.assert_allclose(hvp, numerical_hvp, rtol=1e-5, atol=1e-6)

    def test_regularization_does_not_change_bias_derivatives(self):
        _, curvature = arctan_gradient_and_curvature(
            self.X, self.y, self.weights, self.regularization
        )
        gradient_low, _ = arctan_gradient_and_curvature(
            self.X, self.y, self.weights, 0.1
        )
        gradient_high, _ = arctan_gradient_and_curvature(
            self.X, self.y, self.weights, 1.4
        )
        hvp_low = arctan_hessian_vector_product(
            self.X, self.direction, curvature, 0.1
        )
        hvp_high = arctan_hessian_vector_product(
            self.X, self.direction, curvature, 1.4
        )

        self.assertAlmostEqual(gradient_low[-1], gradient_high[-1])
        self.assertAlmostEqual(hvp_low[-1], hvp_high[-1])


if __name__ == "__main__":
    unittest.main()
