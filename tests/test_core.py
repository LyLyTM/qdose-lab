"""Exact-identity and behaviour tests for qdose-lab.

Paper: Jiang, Li, Ma & Zhang, arXiv:2612.26083.  Population results
are exact Fractions; finite-sample enumeration uses exact multinomial
weights with float estimator algebra.
"""
import unittest
from fractions import Fraction as F

from qdose_lab.core import (
    DOSES, base_population, ridge_population, quantile_of, check_loss,
    expected_check, quantile_argmin_set, weighted_check_objective,
    ls_criterion, ftX_norm_sq, kernel_weights, kernel_target,
    hinge_basis, ls_projection, plugin_quantile, ess, dose_vc,
    walsh_coefficients, mixed_norm_sq, finite_sample_weights,
    solve_exact,
)


class TestPopulation(unittest.TestCase):
    def setUp(self):
        self.pop = base_population(strength=F(2))

    def test_probabilities_normalized(self):
        self.assertEqual(sum(self.pop.px.values()), 1)
        self.assertEqual(sum(self.pop.dose_prob(t) for t in DOSES), 1)
        for t in DOSES:
            self.assertEqual(sum(self.pop.outcome_dist(t).values()), 1)

    def test_no_confounding_strength_one(self):
        pop = base_population(strength=F(1))
        for t in DOSES:
            for x in pop.xs:
                self.assertEqual(pop.pi(t, x), 3)

    def test_oracle_quantiles(self):
        # skewed noise {-1,0,2} w.p. (1/4,1/2,1/4): median below mean
        self.assertEqual(quantile_of(self.pop.outcome_dist(0), F(1, 2)), 0)
        self.assertEqual(self.pop.mean_dose_response(0), F(3, 4))
        self.assertEqual(quantile_of(self.pop.outcome_dist(2), F(1, 4)), 2)
        self.assertEqual(quantile_of(self.pop.outcome_dist(2), F(3, 4)), 3)

    def test_quantile_monotone_in_tau_and_dose(self):
        for t in DOSES:
            qs = [quantile_of(self.pop.outcome_dist(t), F(k, 10))
                  for k in range(1, 10)]
            self.assertEqual(qs, sorted(qs))
        for tau in (F(1, 4), F(1, 2), F(3, 4)):
            qs = [quantile_of(self.pop.outcome_dist(t), tau) for t in DOSES]
            self.assertEqual(qs, sorted(qs))

    def test_check_loss_definition(self):
        self.assertEqual(check_loss(F(2), F(1, 4)), F(1, 2))
        self.assertEqual(check_loss(F(-2), F(1, 4)), F(3, 2))
        self.assertEqual(check_loss(F(0), F(1, 4)), 0)


class TestIdentification(unittest.TestCase):
    def setUp(self):
        self.pop = base_population(strength=F(2))

    def test_identity_2_exact(self):
        # E[pi_t(X) rho_tau(Y-q) | T=t] = E rho_tau(Y*(t)-q) / P(T=t)
        for t in DOSES:
            for tau in (F(1, 4), F(1, 2), F(3, 4)):
                dist = self.pop.outcome_dist(t)
                for q in dist:
                    lhs = weighted_check_objective(
                        self.pop, t, q, tau, lambda x: self.pop.pi(t, x))
                    rhs = expected_check(dist, q, tau) \
                        / self.pop.dose_prob(t)
                    self.assertEqual(lhs, rhs)

    def test_argmin_sets_coincide(self):
        for t in DOSES:
            for tau in (F(1, 4), F(1, 2), F(3, 4)):
                oracle = quantile_argmin_set(self.pop.outcome_dist(t), tau)
                plugin, _ = plugin_quantile(
                    self.pop, t, tau, lambda x: self.pop.pi(t, x))
                self.assertEqual(oracle, plugin)

    def test_naive_weight_biased(self):
        # pi = 1 (ignore confounding) moves the pseudo-true median
        oracle, _ = plugin_quantile(self.pop, 2, F(1, 2),
                                    lambda x: self.pop.pi(2, x))
        naive, _ = plugin_quantile(self.pop, 2, F(1, 2), lambda x: F(1))
        self.assertNotEqual(oracle, naive)

    def test_constant_weight_rescaling_irrelevant(self):
        a, _ = plugin_quantile(self.pop, 2, F(1, 2),
                               lambda x: self.pop.pi(2, x))
        b, _ = plugin_quantile(self.pop, 2, F(1, 2),
                               lambda x: 7 * self.pop.pi(2, x))
        self.assertEqual(a, b)


class TestLSCriterion(unittest.TestCase):
    def setUp(self):
        self.pop = base_population(strength=F(2))

    def test_pi_t_minimizes_criterion_6(self):
        for t in DOSES:
            base = ls_criterion(self.pop, t, lambda x: self.pop.pi(t, x))
            for delta in (F(1, 10), F(-1, 10), F(1, 2)):
                pert = ls_criterion(
                    self.pop, t,
                    lambda x, d=delta: self.pop.pi(t, x) + d * (1 + x[0]))
                self.assertLess(base, pert)

    def test_projection_decomposition_exact(self):
        # L_t(pi_hat) - L_t(pi_t) = ||pi_hat - pi_t||^2_{F_tX}
        for kind in ("const", "linear", "pair_hinge", "saturated"):
            _, pi_hat, _ = ls_projection(self.pop, 2, hinge_basis(2, kind))
            lhs = ls_criterion(self.pop, 2, pi_hat) - ls_criterion(
                self.pop, 2, lambda x: self.pop.pi(2, x))
            self.assertEqual(lhs, ftX_norm_sq(self.pop, 2, pi_hat))

    def test_saturated_basis_exact(self):
        _, pi_hat, _ = ls_projection(self.pop, 2,
                                     hinge_basis(2, "saturated"))
        self.assertEqual(ftX_norm_sq(self.pop, 2, pi_hat), 0)

    def test_additive_equals_linear_on_binary(self):
        # relu(x_j - 1/2) and relu(1/2 - x_j) are affine in x_j on {0,1}
        _, _, v_lin = ls_projection(self.pop, 2, hinge_basis(2, "linear"))
        _, _, v_add = ls_projection(self.pop, 2, hinge_basis(2, "additive"))
        self.assertEqual(v_lin, v_add)

    def test_pair_hinge_recovers_interaction(self):
        _, pi_hat, _ = ls_projection(self.pop, 2,
                                     hinge_basis(2, "pair_hinge"))
        self.assertEqual(ftX_norm_sq(self.pop, 2, pi_hat), 0)
        _, pi_lin, _ = ls_projection(self.pop, 2, hinge_basis(2, "linear"))
        self.assertGreater(ftX_norm_sq(self.pop, 2, pi_lin), 0)

    def test_xor_propensity_additive_floor(self):
        pop = base_population(strength=F(4), xor=True)
        _, pi_lin, _ = ls_projection(pop, 2, hinge_basis(2, "linear"))
        _, pi_pair, _ = ls_projection(pop, 2, hinge_basis(2, "pair_hinge"))
        self.assertGreater(ftX_norm_sq(pop, 2, pi_lin), F(1, 10))
        self.assertEqual(ftX_norm_sq(pop, 2, pi_pair), 0)

    def test_kernel_target_limits(self):
        # h <= 1: triangular kernel sees only s = t on the unit grid
        kt = kernel_target(self.pop, 2, F(1))
        for x in self.pop.xs:
            self.assertEqual(kt[x], self.pop.pi(2, x))
        # h -> infinity: complete pooling, pi* = 3 for every x
        kt = kernel_target(self.pop, 2, F(10 ** 6))
        for x in self.pop.xs:
            self.assertAlmostEqual(float(kt[x]), 3.0, places=4)

    def test_kernel_weights_normalized(self):
        for h in (F(1, 2), F(1), F(2), F(5)):
            self.assertEqual(sum(kernel_weights(h, 1).values()), 1)

    def test_ess_bounds(self):
        self.assertEqual(ess(base_population(strength=F(1)), 2,
                             lambda x: F(3)), 1)
        e = ess(self.pop, 2, lambda x: self.pop.pi(2, x))
        self.assertTrue(0 < e < 1)


class TestDoseVC(unittest.TestCase):
    def setUp(self):
        self.pop = base_population(strength=F(2))

    def test_saturated_z_matches_conditional_quantiles(self):
        # z = (1, x1): every optimal a must attain the optimal value;
        # conditional medians at t=2 are both 2 (flat argmin set)
        val, opts = dose_vc(self.pop, 2, F(1, 2),
                            lambda x: (F(1), F(x[0])))
        self.assertEqual(val, F(1, 2))
        self.assertIn((F(2), F(0)), opts)
        self.assertEqual(
            quantile_of(self.pop.outcome_dist(2, lambda x: x[0] == 0),
                        F(1, 2)), 2)
        self.assertEqual(
            quantile_of(self.pop.outcome_dist(2, lambda x: x[0] == 1),
                        F(1, 2)), 2)

    def test_misspecified_z_unique_optimum(self):
        val, opts = dose_vc(self.pop, 2, F(1, 2),
                            lambda x: (F(1), F(x[0] + x[1])))
        self.assertEqual(opts, [(F(2), F(1, 2))])

    def test_wrong_weight_changes_vc_value(self):
        v_true, _ = dose_vc(self.pop, 2, F(1, 2),
                            lambda x: (F(1), F(x[0] + x[1])))
        v_naive, _ = dose_vc(self.pop, 2, F(1, 2),
                             lambda x: (F(1), F(x[0] + x[1])),
                             pi_fun=lambda x: F(1))
        self.assertNotEqual(v_true, v_naive)


class TestWalsh(unittest.TestCase):
    def test_parseval(self):
        pop = base_population(strength=F(2))
        coefs = walsh_coefficients(pop, 2)
        self.assertEqual(sum(c * c for c in coefs.values()),
                         sum(pop.px[x] * pop.pi(2, x) ** 2
                             for x in pop.xs))

    def test_additive_error_is_interaction_energy(self):
        # L^2(px) error of additive projection = sum_{|S|>=2} c_S^2;
        # compare against LS projection under px-weighted norm via
        # saturated-vs-linear criterion gap sign only (different norm),
        # here check the Walsh identity directly on ridge populations.
        for kind in ("ridge", "interaction"):
            pop = ridge_population(4, kind)
            coefs = walsh_coefficients(pop, 2)
            inter = sum(c * c for S, c in coefs.items() if len(S) >= 2)
            if kind == "interaction":
                # parity pi: all energy in the full interaction mode
                self.assertEqual(inter, sum(c * c for c in coefs.values())
                                 - coefs[()] ** 2)
            self.assertGreaterEqual(mixed_norm_sq(pop, 2),
                                    sum(c * c for c in coefs.values()))


class TestFiniteSample(unittest.TestCase):
    def test_enumeration_moments_sane(self):
        pop = base_population(strength=F(2))
        res = finite_sample_weights(pop, 2, 4, hinge_basis(2, "linear"),
                                    h=F(3), ridge=0.01)
        self.assertGreater(res["ls_mse"], 0)
        self.assertGreater(res["ipw_mse"], 0)
        self.assertTrue(0 <= res["ls_neg"] <= 1)
        self.assertTrue(0 <= res["empty_cell"] <= 1)

    def test_narrow_kernel_ls_unstable(self):
        # h = 1 on the unit dose grid: quadratic term sees only T = t
        # units; near-singular normal equations explode the LS weight,
        # while smoothed IPW stays bounded.
        pop = base_population(strength=F(2))
        narrow = finite_sample_weights(pop, 2, 6,
                                       hinge_basis(2, "linear"),
                                       h=F(1), ridge=1e-8)
        wide = finite_sample_weights(pop, 2, 6,
                                     hinge_basis(2, "linear"),
                                     h=F(3), ridge=0.01)
        self.assertGreater(narrow["ls_mse"], 100 * wide["ls_mse"])
        self.assertLess(wide["ls_mse"], wide["ipw_mse"])


class TestLinearAlgebra(unittest.TestCase):
    def test_solve_exact(self):
        g = solve_exact([[F(2), F(1)], [F(1), F(3)]], [F(5), F(10)])
        self.assertEqual(g, [F(1), F(3)])

    def test_solve_exact_free_variable_zero(self):
        g = solve_exact([[F(1), F(1)], [F(2), F(2)]], [F(3), F(6)])
        self.assertEqual(g, [F(3), F(0)])


if __name__ == "__main__":
    unittest.main()


class TestWeightedCDF(unittest.TestCase):
    def test_oracle_weight_recovers_cdf_exactly(self):
        from qdose_lab.core import weighted_cdf
        pop = base_population(strength=F(4))
        for t in DOSES:
            dist = pop.outcome_dist(t)
            for q in dist:
                self.assertEqual(
                    weighted_cdf(pop, t, q, lambda x: pop.pi(t, x)),
                    sum(pr for y, pr in dist.items() if y <= q))

    def test_naive_cdf_biased(self):
        from qdose_lab.core import weighted_cdf
        pop = base_population(strength=F(4))
        dist = pop.outcome_dist(2)
        sup = max(abs(weighted_cdf(pop, 2, q, lambda x: F(1))
                      - sum(pr for y, pr in dist.items() if y <= q))
                  for q in dist)
        self.assertGreater(sup, 0)
