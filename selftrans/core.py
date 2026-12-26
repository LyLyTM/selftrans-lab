"""Dự trữ Markov bị chặn dung lượng: tổn thất log-xác suất mỗi thao tác.

Hình thức hoá của lab (chỉ đọc abstract arXiv:2612.40819): mỗi thao tác,
hệ tiêu thụ U và sửa đổi/nạp R; dự trữ x trong [0, C] thay đổi theo
D = R - U. Các thiết kế có cùng phân phối biên của U và R nhưng ghép cặp
(khớp tương quan) khác nhau. "Sống sót sẵn sàng" = dự trữ không rời khỏi
khoảng [lo, C]; xác suất sống sót dài hạn suy giảm như rho(C)^T với rho là
trị riêng Perron của ma trận chuyển bị hấp thụ ở biên, và tổn thất mỗi
thao tác là -log rho(C). Mọi đại lượng hữu hạn (phân phối dừng, xác suất
chạm biên, thời gian phục vụ, xác suất sống sót T bước) tính exact bằng
Fraction; rho tính float bằng Lanczos (D đối xứng) hoặc lặp lũy thừa.
"""
from fractions import Fraction as F
import math

# ---------- thiết kế: phân phối chung của (U, R) ----------

def comonotonic():
    """R = U: dự trữ không bao giờ đổi (hiệp phương sai suy biến)."""
    return {(u, u): F(1, 3) for u in range(3)}


def independent():
    return {(u, r): F(1, 9) for u in range(3) for r in range(3)}


def countermonotonic():
    """R = 2 - U: nạp nhiều nhất đúng lúc tiêu ít nhất và ngược lại."""
    return {(u, 2 - u): F(1, 3) for u in range(3)}


def mixture(t):
    """t * comonotonic + (1-t) * independent, t hữu tỉ trong [0, 1]."""
    a, b = comonotonic(), independent()
    keys = set(a) | set(b)
    return {k: t * a.get(k, F(0)) + (1 - t) * b.get(k, F(0)) for k in keys}


def drift_design(sign):
    """U, R độc lập; R lệch trung bình 1 + sign/4 (sign = -1, 0, +1).

    Biên của U cố định (1/4, 1/2, 1/4); biên của R dịch chuyển.
    """
    up = (F(1, 4), F(1, 2), F(1, 4))
    rp = {0: up, 1: (F(1, 8), F(1, 2), F(3, 8)),
          -1: (F(3, 8), F(1, 2), F(1, 8))}[sign]
    return {(u, r): up[u] * rp[r] for u in range(3) for r in range(3)}


def marginals(joint):
    mu, mr = {}, {}
    for (u, r), p in joint.items():
        mu[u] = mu.get(u, F(0)) + p
        mr[r] = mr.get(r, F(0)) + p
    return mu, mr


def increments(joint):
    """Phân phối của D = R - U, exact."""
    D = {}
    for (u, r), p in joint.items():
        if p:
            D[r - u] = D.get(r - u, F(0)) + p
    return dict(sorted(D.items()))


def mean_var(dist):
    mu = sum(d * p for d, p in dist.items())
    var = sum(d * d * p for d, p in dist.items()) - mu * mu
    return mu, var


def covariance(joint):
    eu = sum(u * p for (u, r), p in joint.items())
    er = sum(r * p for (u, r), p in joint.items())
    eur = sum(u * r * p for (u, r), p in joint.items())
    return eur - eu * er


# ---------- đại số tuyến tính exact ----------

def solve_linear(A, b):
    """Khử Gauss-Jordan exact trên Fraction."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * bv for a, bv in zip(M[i], M[c])]
    return [M[i][n] for i in range(n)]


# ---------- dự trữ bị cắt [0, C]: phân phối dừng, nạp bị từ chối ----------

def stationary_clipped(D, C):
    """Phân phối dừng exact của x' = clip(x + D, 0, C)."""
    n = C + 1
    A = [[F(0)] * n for _ in range(n)]
    for x in range(n):
        for d, p in D.items():
            y = min(C, max(0, x + d))
            A[y][x] += p
    for i in range(n):
        A[i][i] -= 1
    A[n - 1] = [F(1)] * n
    b = [F(0)] * (n - 1) + [F(1)]
    return solve_linear(A, b)


def rejection_rates(D, C):
    """(nạp bị từ chối, thiếu hụt) trung bình mỗi thao tác ở trạng thái dừng.

    Nạp bị từ chối = phần vượt trần max(0, x + D - C); thiếu hụt =
    max(0, -(x + D)). Exact.
    """
    pi = stationary_clipped(D, C)
    rej = sum(pi[x] * sum(p * max(0, x + d - C) for d, p in D.items())
              for x in range(C + 1))
    short = sum(pi[x] * sum(p * max(0, -(x + d)) for d, p in D.items())
                for x in range(C + 1))
    return rej, short


# ---------- chạm biên / thời gian phục vụ exact ----------

def hitting_probability(D, lo, hi, x):
    """P(chạm >= hi trước khi chạm <= lo | bắt đầu x), lo < x < hi. Exact."""
    states = list(range(lo + 1, hi))
    idx = {s: i for i, s in enumerate(states)}
    A = [[F(1) if i == j else F(0) for j in states] for i in states]
    b = [F(0)] * len(states)
    for s in states:
        for d, p in D.items():
            if s + d >= hi:
                b[idx[s]] += p
            elif s + d > lo:
                A[idx[s]][idx[s + d]] -= p
    return solve_linear(A, b)[idx[x]]


def expected_service_duration(D, lo, C, x):
    """Thời gian kỳ vọng ở trong [lo, C] (cắt trần tại C) trước khi tụt < lo."""
    states = list(range(lo, C + 1))
    idx = {s: i for i, s in enumerate(states)}
    A = [[F(1) if i == j else F(0) for j in states] for i in states]
    b = [F(1)] * len(states)
    for s in states:
        for d, p in D.items():
            ns = min(C, s + d)
            if ns >= lo:
                A[idx[s]][idx[ns]] -= p
    return solve_linear(A, b)[idx[x]]


def survival_probability(D, C, T, x, lo=0):
    """P(dự trữ ở trong [lo, C] suốt T thao tác | bắt đầu x). Exact DP."""
    dist = {x: F(1)}
    for _ in range(T):
        nd = {}
        for s, ps in dist.items():
            for d, p in D.items():
                ns = s + d
                if lo <= ns <= C:
                    nd[ns] = nd.get(ns, F(0)) + ps * p
        dist = nd
        if not dist:
            break
    return sum(dist.values(), F(0))


# ---------- trị riêng Perron / tổn thất mỗi thao tác ----------

def _matvec_1d(D, C, lo, v):
    return [sum(float(p) * v[s + d - lo] for d, p in D.items()
                if lo <= s + d <= C)
            for s in range(lo, C + 1)]


def _lanczos_max(matvec, n, seed_vec, steps=80):
    """Trị riêng lớn nhất của toán tử đối xứng qua Lanczos + QR trên ma
    trận ba đường chéo (float)."""
    q = seed_vec[:]
    norm = math.sqrt(sum(a * a for a in q))
    q = [a / norm for a in q]
    Q = [q]
    alphas, betas = [], []
    q_prev = [0.0] * n
    beta = 0.0
    for _ in range(min(steps, n)):
        w = matvec(q)
        alpha = sum(a * b for a, b in zip(q, w))
        alphas.append(alpha)
        w = [wi - alpha * qi - beta * qp
             for wi, qi, qp in zip(w, q, q_prev)]
        # trực giao hoá lại đầy đủ cho ổn định
        for qq in Q:
            c = sum(a * b for a, b in zip(w, qq))
            w = [a - c * b for a, b in zip(w, qq)]
        beta = math.sqrt(sum(a * a for a in w))
        if beta < 1e-14:
            break
        betas.append(beta)
        q_prev, q = q, [a / beta for a in w]
        Q.append(q)
    # trị riêng lớn nhất của ma trận ba đường chéo bằng chia đôi Sturm
    m = len(alphas)
    betas = betas[:m - 1]

    def count_above(lam):
        # số trị riêng > lam qua dãy Sturm của (T - lam I)
        cnt = 0
        d = alphas[0] - lam
        if d > 0:
            cnt += 1
        for i in range(1, m):
            if d == 0:
                d = 1e-300
            d = (alphas[i] - lam) - betas[i - 1] ** 2 / d
            if d > 0:
                cnt += 1
        return cnt

    lo_b, hi_b = -2.0, 2.0
    for _ in range(200):
        mid = (lo_b + hi_b) / 2
        if count_above(mid) >= 1:
            lo_b = mid
        else:
            hi_b = mid
    return (lo_b + hi_b) / 2


def perron_rho(D, C, lo=0):
    """rho(C): hệ số sống sót dài hạn mỗi thao tác trong [lo, C]."""
    n = C - lo + 1
    if all(p == 0 or d == 0 for d, p in D.items()):
        return 1.0
    symmetric = all(D.get(d, F(0)) == D.get(-d, F(0)) for d in D)
    if symmetric:
        seed = [math.sin(math.pi * (i + 1) / (n + 1)) for i in range(n)]
        return _lanczos_max(lambda v: _matvec_1d(D, C, lo, v), n, seed)
    # lặp lũy thừa + thương Rayleigh cho D bất đối xứng (có drift)
    v = [math.sin(math.pi * (i + 1) / (n + 1)) for i in range(n)]
    prev = None
    for _ in range(200000):
        w = _matvec_1d(D, C, lo, v)
        rq = sum(a * b for a, b in zip(v, w)) / sum(a * a for a in v)
        m = max(w)
        v = [a / m for a in w]
        if prev is not None and abs(rq - prev) < 1e-15:
            return rq
        prev = rq
    return prev


def loss_per_operation(D, C, lo=0):
    return -math.log(perron_rho(D, C, lo))


def perron_rho_2d(pairs, C):
    """Hai dự trữ (x, y) trong [0, C]^2, tăng (dx, dy) ~ pairs (đối xứng).
    Sống sót khi cả hai còn trong khoảng."""
    n = C + 1
    idx = {(x, y): x * n + y for x in range(n) for y in range(n)}
    items = [((dx, dy), float(p)) for (dx, dy), p in pairs.items() if p]

    def matvec(v):
        w = [0.0] * (n * n)
        for x in range(n):
            for y in range(n):
                acc = 0.0
                for (dx, dy), p in items:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx <= C and 0 <= ny <= C:
                        acc += p * v[idx[(nx, ny)]]
                w[idx[(x, y)]] = acc
        return w

    seed = [math.sin(math.pi * (x + 1) / (n + 1)) *
            math.sin(math.pi * (y + 1) / (n + 1))
            for x in range(n) for y in range(n)]
    return _lanczos_max(matvec, n * n, seed, steps=60)


# ---------- nghiêng mũ (exponential tilt) cân bằng drift ----------

def tilt_to_balance(D):
    """Tìm s sao cho luật nghiêng q(d) ∝ p(d) e^{s d} có trung bình 0.

    Trả (s, KL(q||p), var của q). KL là chi phí log-xác suất mỗi thao tác
    để ép một thiết kế có drift thành cân bằng.
    """
    def tilted(s):
        w = {d: float(p) * math.exp(s * d) for d, p in D.items()}
        Z = sum(w.values())
        return {d: v / Z for d, v in w.items()}, math.log(Z)

    lo, hi = -4.0, 4.0
    for _ in range(200):
        mid = (lo + hi) / 2
        q, _ = tilted(mid)
        if sum(d * p for d, p in q.items()) < 0:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    q, logZ = tilted(s)
    kl = sum(p * (s * d - logZ) for d, p in q.items())
    var = sum(d * d * p for d, p in q.items())
    return s, kl, var
