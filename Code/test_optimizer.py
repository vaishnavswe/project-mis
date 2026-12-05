
import unittest
import numpy as np

from optimizer import (
    conjugate_gradient,
    armijo_line_search,
    newton_cg
)


# ==========================================
# Part 1: Conjugate Gradient Tests
# ==========================================

class TestConjugateGradient(unittest.TestCase):

    def test_simple_linear_system(self):
        H = np.array([
            [4.0, 1.0],
            [1.0, 3.0]
        ])

        b = np.array([1.0, 2.0])

        def hvp(v):
            return H @ v

        d, iterations = conjugate_gradient(hvp, b)

        expected = np.linalg.solve(H, b)

        np.testing.assert_allclose(
            d, expected, rtol=1e-6, atol=1e-8
        )

    def test_residual(self):
        H = np.array([
            [5.0, 2.0],
            [2.0, 4.0]
        ])

        b = np.array([3.0, 1.0])

        d, iterations = conjugate_gradient(
            lambda v: H @ v, b
        )

        residual = b - H @ d

        self.assertLess(np.linalg.norm(residual), 1e-8)

    def test_zero_rhs(self):
        b = np.zeros(3)

        d, iterations = conjugate_gradient(
            lambda v: v, b
        )

        np.testing.assert_allclose(d, np.zeros(3))
        self.assertEqual(iterations, 0)


# ==========================================
# Part 2: Armijo Line Search Tests
# ==========================================

class TestArmijoLineSearch(unittest.TestCase):

    def setUp(self):
        self.objective = lambda w: 0.5 * np.sum(w * w)
        self.w = np.array([4.0])
        self.g = self.w.copy()

    def test_accept_full_step(self):
        d = -self.g

        alpha = armijo_line_search(
            self.objective, self.w, self.g, d
        )

        self.assertAlmostEqual(alpha, 1.0)

    def test_backtracking(self):
        d = -4.0 * self.g

        alpha = armijo_line_search(
            self.objective, self.w, self.g, d
        )

        self.assertAlmostEqual(alpha, 0.25)

    def test_armijo_condition(self):
        d = -4.0 * self.g
        c = 1e-4

        alpha = armijo_line_search(
            self.objective, self.w, self.g, d, c=c
        )

        new_w = self.w + alpha * d

        lhs = self.objective(new_w)

        rhs = (
            self.objective(self.w)
            + c * alpha * np.sum(self.g * d)
        )

        self.assertGreater(alpha, 0.0)
        self.assertLessEqual(lhs, rhs)

    def test_non_descent_direction(self):
        d = self.g.copy()

        alpha = armijo_line_search(
            self.objective, self.w, self.g, d
        )

        self.assertEqual(alpha, 0.0)


# ==========================================
# Part 3: Newton-CG Tests
# ==========================================

class TestNewtonCG(unittest.TestCase):

    def setUp(self):
        self.A = np.array([
            [4.0, 1.0],
            [1.0, 3.0]
        ])

        self.b = np.array([1.0, 2.0])
        self.w0 = np.zeros(2)

    def objective(self, w):
        return 0.5 * w @ self.A @ w - self.b @ w

    def gradient_and_curvature(self, w):
        gradient = self.A @ w - self.b
        return gradient, None

    def hessian_vector_product(self, v, curvature):
        return self.A @ v

    def run_solver(self):
        return newton_cg(
            self.objective,
            self.gradient_and_curvature,
            self.hessian_vector_product,
            self.w0
        )

    def test_optimal_solution(self):
        result = self.run_solver()

        expected = np.linalg.solve(self.A, self.b)

        np.testing.assert_allclose(
            result["weights"],
            expected,
            rtol=1e-6,
            atol=1e-8
        )

    def test_convergence(self):
        result = self.run_solver()

        self.assertTrue(result["converged"])

        self.assertLessEqual(
            result["history"][-1]["gradient_norm"],
            1e-6
        )

    def test_objective_decreases(self):
        result = self.run_solver()

        losses = [
            item["objective"]
            for item in result["history"]
        ]

        self.assertTrue(
            np.all(np.diff(losses) <= 1e-10)
        )

    def test_iteration_counters(self):
        result = self.run_solver()

        self.assertEqual(
            result["outer_iterations"], 1
        )

        self.assertEqual(
            result["cg_iterations"], 2
        )

        self.assertEqual(
            result["hvp_calls"], 2
        )


if __name__ == "__main__":
    unittest.main()
