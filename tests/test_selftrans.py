import math
import unittest
from fractions import Fraction as F

from selftrans.core import (
    comonotonic, independent, countermonotonic, mixture, drift_design,
    marginals, increments, mean_var, covariance, stationary_clipped,
    rejection_rates, hitting_probability, expected_service_duration,
    survival_probability, perron_rho, loss_per_operation, perron_rho_2d,
    tilt_to_balance,
)

UNIFORM3 = {0: F(1, 3), 1: F(1, 3), 2: F(1, 3)}


class TestDesigns(unittest.TestCase):
    def test_identical_marginals(self):
        for J in (comonotonic(), independent(), countermonotonic(),
                  mixture(F(3, 5)), mixture(F(1, 7))):
            mu, mr = marginals(J)
            self.assertEqual(mu, UNIFORM3)
            self.assertEqual(mr, UNIFORM3)

    def test_increment_variances_exact(self):
        cases = [(comonotonic(), F(0)), (independent(), F(4, 3)),
                 (countermonotonic(), F(8, 3)), (mixture(F(3, 5)), F(8, 15))]
        for J, var in cases:
            mu, v = mean_var(increments(J))
            self.assertEqual(mu, F(0))
            self.assertEqual(v, var)

    def test_covariances_exact(self):
        self.assertEqual(covariance(comonotonic()), F(2, 3))
        self.assertEqual(covariance(independent()), F(0))
        self.assertEqual(covariance(countermonotonic()), F(-2, 3))
        self.assertEqual(covariance(mixture(F(3, 5))), F(2, 5))

    def test_fivefold_variance_ratio_exact(self):
        _, v_counter = mean_var(increments(countermonotonic()))
        _, v_mix = mean_var(increments(mixture(F(3, 5))))
        self.assertEqual(v_counter / v_mix, F(5))

    def test_mixture_is_lazy_independent(self):
        # D của mixture(3/5) = 3/5 delta_0 + 2/5 D_độc lập
        D_mix = increments(mixture(F(3, 5)))
        D_ind = increments(independent())
        for d in D_ind:
            expect = F(2, 5) * D_ind[d] + (F(3, 5) if d == 0 else F(0))
            self.assertEqual(D_mix[d], expect)

    def test_drift_designs(self):
        for sign, mu in [(-1, F(-1, 4)), (0, F(0)), (1, F(1, 4))]:
            m, v = mean_var(increments(drift_design(sign)))
            self.assertEqual(m, mu)
        _, v = mean_var(increments(drift_design(1)))
        self.assertEqual(v, F(15, 16))


class TestStationary(unittest.TestCase):
    def test_stationary_sums_and_symmetry(self):
        D = increments(independent())
        pi = stationary_clipped(D, 16)
        self.assertEqual(sum(pi), F(1))
        self.assertEqual(pi, pi[::-1])

    def test_laziness_keeps_stationary(self):
        # mixture(3/5) lười hơn nhưng cùng phân phối dừng với độc lập
        pi_ind = stationary_clipped(increments(independent()), 12)
        pi_mix = stationary_clipped(increments(mixture(F(3, 5))), 12)
        self.assertEqual(pi_ind, pi_mix)

    def test_rejection_scales_with_laziness(self):
        rej_ind, short_ind = rejection_rates(increments(independent()), 12)
        rej_mix, short_mix = rejection_rates(increments(mixture(F(3, 5))), 12)
        self.assertEqual(rej_mix, F(2, 5) * rej_ind)
        self.assertEqual(rej_ind, short_ind)  # đối xứng hai biên

    def test_counter_parity_stationary(self):
        # countermonotonic nhảy chẵn: từ 0 chỉ tới được trạng thái chẵn,
        # phân phối dừng trên lớp chẵn là đều (C=8: 5 trạng thái, 1/5 mỗi)
        pi = stationary_clipped(increments(countermonotonic()), 8)
        self.assertEqual(pi[0], F(1, 5))
        self.assertEqual(pi[2], F(1, 5))
        # nghiệm tuyến tính duy nhất khi áp sum=1 vẫn cho lớp lẻ bằng 0?
        # chuỗi có hai lớp đóng; hệ có nghiệm không duy nhất nên chỉ
        # kiểm tra tính dừng của nghiệm trả về
        D = increments(countermonotonic())
        nxt = [F(0)] * 9
        for x in range(9):
            for d, p in D.items():
                nxt[min(8, max(0, x + d))] += pi[x] * p
        self.assertEqual(nxt, pi)


class TestHittingAndDuration(unittest.TestCase):
    def test_gamblers_ruin_simple_walk(self):
        D = {-1: F(1, 2), 1: F(1, 2)}
        self.assertEqual(hitting_probability(D, 0, 10, 3), F(3, 10))
        self.assertEqual(hitting_probability(D, 0, 10, 7), F(7, 10))

    def test_entry_probability_decreases_with_capacity(self):
        D = increments(independent())
        e8 = hitting_probability(D, 0, 4, 1)
        e16 = hitting_probability(D, 0, 8, 1)
        e32 = hitting_probability(D, 0, 16, 1)
        self.assertGreater(e8, e16)
        self.assertGreater(e16, e32)

    def test_duration_grows_quadratically(self):
        D = increments(independent())
        d16 = expected_service_duration(D, 8, 16, 16)
        d32 = expected_service_duration(D, 16, 32, 32)
        self.assertGreater(d32, 3 * d16)  # tiến về hệ số 4

    def test_survival_exact_small(self):
        D = {-1: F(1, 2), 1: F(1, 2)}
        # C=2, bắt đầu 1: sống sót 1 bước chắc chắn, 2 bước 1/2
        self.assertEqual(survival_probability(D, 2, 1, 1), F(1))
        self.assertEqual(survival_probability(D, 2, 2, 1), F(1, 2))

    def test_survival_matches_rho_asymptotically(self):
        D = increments(independent())
        T = 400
        p = float(survival_probability(D, 8, T, 4))
        rate = -math.log(p) / T
        self.assertAlmostEqual(rate, loss_per_operation(D, 8), delta=0.002)


class TestLossScaling(unittest.TestCase):
    def test_comonotonic_zero_loss(self):
        D = increments(comonotonic())
        self.assertEqual(perron_rho(D, 16), 1.0)
        self.assertEqual(loss_per_operation(D, 16), 0.0)

    def test_inverse_square_scaling(self):
        D = increments(independent())
        c2 = [C * C * loss_per_operation(D, C) for C in (16, 32, 64)]
        # tăng dần về pi^2 Var/2 = 2 pi^2/3
        self.assertLess(c2[0], c2[1])
        self.assertLess(c2[1], c2[2])
        self.assertLess(c2[2], 2 * math.pi ** 2 / 3)
        self.assertGreater(c2[2], 0.9 * 2 * math.pi ** 2 / 3)

    def test_loss_ratio_approaches_five(self):
        D_c = increments(countermonotonic())
        D_m = increments(mixture(F(3, 5)))
        r16 = loss_per_operation(D_c, 16) / loss_per_operation(D_m, 16)
        r64 = loss_per_operation(D_c, 64) / loss_per_operation(D_m, 64)
        self.assertLess(r16, r64)
        self.assertLess(r64, 5.0)
        self.assertGreater(r64, 4.7)

    def test_drift_loss_saturates_at_tilt_cost(self):
        D = increments(drift_design(-1))
        _, kl, _ = tilt_to_balance(D)
        l32 = loss_per_operation(D, 32)
        l64 = loss_per_operation(D, 64)
        self.assertGreater(l32, l64)
        self.assertGreater(l64, kl)
        self.assertLess(l64 - kl, 0.002)

    def test_drift_sign_symmetry(self):
        lp = loss_per_operation(increments(drift_design(1)), 24)
        lm = loss_per_operation(increments(drift_design(-1)), 24)
        self.assertAlmostEqual(lp, lm, delta=1e-9)

    def test_readiness_width_scaling(self):
        D = increments(independent())
        # cùng độ rộng hiệu dụng 16: [0,16] và [16,32] tổn thất bằng nhau
        self.assertAlmostEqual(loss_per_operation(D, 16, lo=0),
                               loss_per_operation(D, 32, lo=16), delta=1e-12)
        self.assertGreater(loss_per_operation(D, 32, lo=24),
                           loss_per_operation(D, 32, lo=0))


class TestTwoReserves(unittest.TestCase):
    def setUp(self):
        self.D = increments(independent())

    def test_independent_pair_squares_rho(self):
        pairs = {(a, b): pa * pb for a, pa in self.D.items()
                 for b, pb in self.D.items()}
        rho2 = perron_rho_2d(pairs, 10)
        self.assertAlmostEqual(rho2, perron_rho(self.D, 10) ** 2, delta=1e-9)

    def test_singular_covariance_equals_single(self):
        comono = {(a, a): pa for a, pa in self.D.items()}
        exchange = {(a, -a): pa for a, pa in self.D.items()}
        rho1 = perron_rho(self.D, 12)
        self.assertAlmostEqual(perron_rho_2d(comono, 12), rho1, delta=1e-9)
        self.assertAlmostEqual(perron_rho_2d(exchange, 12), rho1, delta=1e-9)


class TestTilt(unittest.TestCase):
    def test_tilt_balances_and_kl_positive(self):
        D = increments(drift_design(-1))
        s, kl, var = tilt_to_balance(D)
        self.assertGreater(s, 0)
        self.assertGreater(kl, 0)
        self.assertAlmostEqual(kl, 0.033124, delta=1e-5)
        self.assertLess(var, 1.0)


if __name__ == "__main__":
    unittest.main()
