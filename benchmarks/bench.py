"""Benchmark 10 bảng cho selftrans-lab. Chạy: python3 -m benchmarks.bench"""
import math
import time
from fractions import Fraction as F

from selftrans.core import (
    comonotonic, independent, countermonotonic, mixture, drift_design,
    increments, mean_var, covariance, stationary_clipped, rejection_rates,
    hitting_probability, expected_service_duration, survival_probability,
    perron_rho, loss_per_operation, perron_rho_2d, tilt_to_balance,
)

DESIGNS = [("comonotonic R=U", comonotonic()),
           ("mixture t=3/5", mixture(F(3, 5))),
           ("independent", independent()),
           ("countermonotonic R=2-U", countermonotonic())]


def table1():
    print("== 1. Cùng biên U,R ~ đều{0,1,2}, khác ghép cặp ==")
    for name, J in DESIGNS:
        mu, var = mean_var(increments(J))
        print(f"{name:26s} Cov(U,R)={str(covariance(J)):>5s}  "
              f"E[D]={mu}  Var(D)={var} ({float(var):.4f})  "
              f"pi^2 Var/2={math.pi**2 * float(var) / 2:.4f}")


def table2():
    print("\n== 2. Tổn thất mỗi thao tác -log rho(C), nhân C^2 ==")
    print("C      " + "".join(f"{n.split()[0]:>16s}" for n, _ in DESIGNS[1:]))
    for C in (4, 6, 8, 12, 16, 24, 32, 48, 64):
        row = []
        for _, J in DESIGNS[1:]:
            loss = loss_per_operation(increments(J), C)
            row.append(f"{C*C*loss:16.4f}")
        print(f"{C:<7d}" + "".join(row))


def table3():
    print("\n== 3. Tỉ lệ tổn thất cùng biên: counter/mixture -> 5, "
          "counter/indep -> 2 ==")
    D_c = increments(countermonotonic())
    D_m = increments(mixture(F(3, 5)))
    D_i = increments(independent())
    for C in (8, 16, 32, 64):
        print(f"C={C:<3d} counter/mixture="
              f"{loss_per_operation(D_c, C)/loss_per_operation(D_m, C):.4f}  "
              f"counter/indep="
              f"{loss_per_operation(D_c, C)/loss_per_operation(D_i, C):.4f}")
    # hệ số mũ khớp log-log cho independent, C=16..64
    xs = [math.log(C) for C in (16, 24, 32, 48, 64)]
    ys = [math.log(loss_per_operation(D_i, C)) for C in (16, 24, 32, 48, 64)]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) /
             sum((x - mx) ** 2 for x in xs))
    print(f"dốc log-log tổn thất independent (C=16..64): {slope:.4f}")


def table4():
    print("\n== 4. Drift: cân bằng thì 1/C^2, lệch drift thì bão hoà ==")
    for sign in (-1, 0, 1):
        D = increments(drift_design(sign))
        mu, var = mean_var(D)
        cells = "  ".join(
            f"C={C}: {loss_per_operation(D, C):.6f}" for C in (8, 16, 32, 64))
        print(f"mu={str(mu):>5s} Var={float(var):.4f}  {cells}")


def table5():
    print("\n== 5. Vùng sẵn sàng [lo, C] với C=32 (independent): "
          "độ rộng quyết định ==")
    D = increments(independent())
    for lo in (0, 8, 16, 24):
        loss = loss_per_operation(D, 32, lo=lo)
        print(f"lo={lo:<3d} rộng={32-lo:<3d} loss={loss:.6f}  "
              f"rộng^2*loss={(32-lo)**2 * loss:.4f}")


def table6():
    print("\n== 6. Vào phục vụ / thời lượng / tần suất quan sát "
          "(independent, sẵn sàng x>=C/2) ==")
    D = increments(independent())
    for C in (8, 16, 32):
        r = C // 2
        entry = hitting_probability(D, 0, r, 1)
        dur = expected_service_duration(D, r, C, C)
        pi = stationary_clipped(D, C)
        freq = sum(pi[r:])
        print(f"C={C:<3d} P(vào từ x=1)={float(entry):.4f}  "
              f"E[thời lượng từ đầy]={float(dur):9.2f} "
              f"( /C^2={float(dur)/C**2:.4f})  "
              f"tần suất dừng P(x>=C/2)={float(freq):.4f}")


def table7():
    print("\n== 7. Nạp bị từ chối ở trạng thái dừng (exact, hiện float) ==")
    for name, J in DESIGNS[1:]:
        D = increments(J)
        for C in (8, 16, 32):
            rej, short = rejection_rates(D, C)
            pi = stationary_clipped(D, C)
            print(f"{name:26s} C={C:<3d} pi_0={float(pi[0]):.4f}  "
                  f"từ chối={float(rej):.5f} (xC={float(rej*C):.4f})  "
                  f"thiếu hụt={float(short):.5f}")


def table8():
    print("\n== 8. Nghiêng mũ cân bằng drift -1/4: chi phí KL + phần 1/C^2 ==")
    D = increments(drift_design(-1))
    s, kl, var = tilt_to_balance(D)
    print(f"s={s:.6f}  KL={kl:.6f}  Var luật nghiêng={var:.4f}  "
          f"pi^2 Var/2={math.pi**2 * var / 2:.4f}")
    for C in (8, 16, 32, 64):
        loss = loss_per_operation(D, C)
        print(f"C={C:<3d} loss={loss:.6f}  loss-KL={loss-kl:.6f}  "
              f"C^2(loss-KL)={C*C*(loss-kl):.4f}")


def table9():
    print("\n== 9. Hai dự trữ cùng lúc: độc lập nhân đôi, suy biến thì không ==")
    D = increments(independent())
    pairs = {
        "độc lập": {(a, b): pa * pb for a, pa in D.items()
                    for b, pb in D.items()},
        "cùng tăng (a,a)": {(a, a): pa for a, pa in D.items()},
        "trao đổi (a,-a)": {(a, -a): pa for a, pa in D.items()},
    }
    for C in (6, 8, 12, 16):
        single = loss_per_operation(D, C)
        cells = "  ".join(
            f"{name}={-math.log(perron_rho_2d(p, C)):.6f}"
            for name, p in pairs.items())
        print(f"C={C:<3d} một dự trữ={single:.6f}  {cells}")


def table10():
    print("\n== 10. Sống sót hữu hạn exact so tiệm cận rho^T (independent) ==")
    D = increments(independent())
    for C, T, x in ((8, 50, 4), (8, 200, 4), (8, 200, 8), (16, 200, 8),
                    (16, 800, 8)):
        p = survival_probability(D, C, T, x)
        rho = perron_rho(D, C)
        print(f"C={C:<3d} T={T:<4d} x0={x:<3d} P exact={float(p):.6e}  "
              f"-logP/T={-math.log(float(p))/T:.6f}  "
              f"-log rho={-math.log(rho):.6f}  "
              f"P/rho^T={float(p)/rho**T:.4f}")


def main():
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10):
        fn()
    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")


if __name__ == "__main__":
    main()
