"""Mathematical core: LTI systems, Hankel matrices, the uncertainty cone and the gap.

No input/output and no plotting. Time series are arrays of shape (T, q); a trajectory
on the horizon L is a vector of length qL that stacks the samples w(1), ..., w(L).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag

# ---------------------------------------------------------------- systems


@dataclass
class System:
    """Discrete-time LTI system x+ = A x + B u, y = C x (D = 0), plus its real-block data."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    P: np.ndarray = field(repr=False)          # orthogonal similarity, A = P blkdiag P^T
    blocks: list = field(repr=False)           # [(radius, angle)] or [(radius, None)] for real

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[1]

    @property
    def p(self) -> int:
        return self.C.shape[0]

    @property
    def q(self) -> int:
        return self.m + self.p


def _block(radius: float, angle: float | None) -> np.ndarray:
    """Real 2x2 rotation-scaling block (complex pair) or 1x1 real pole."""
    if angle is None:
        return np.array([[radius]])
    c, s = np.cos(angle), np.sin(angle)
    return radius * np.array([[c, -s], [s, c]])


def assemble_A(P: np.ndarray, blocks: list) -> np.ndarray:
    """A := P blkdiag(blocks) P^T."""
    return P @ block_diag(*[_block(r, a) for r, a in blocks]) @ P.T


def random_system(rng: np.random.Generator, n: int, m: int, p: int) -> System:
    """Random stable minimal system: complex pole pairs (+ one real pole if n odd)."""
    blocks = []
    for _ in range(n // 2):
        blocks.append((rng.uniform(0.6, 0.95), rng.uniform(0.1 * np.pi, 0.9 * np.pi)))
    if n % 2:
        blocks.append((rng.uniform(0.6, 0.95) * rng.choice([-1.0, 1.0]), None))
    P, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = assemble_A(P, blocks)
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))
    return System(A, B, C, P, blocks)


def ctrb(system: System) -> np.ndarray:
    """Controllability matrix [B AB ... A^{n-1}B]."""
    cols, M = [], system.B
    for _ in range(system.n):
        cols.append(M)
        M = system.A @ M
    return np.hstack(cols)


def obsv(system: System, k: int) -> np.ndarray:
    """Observability matrix O_k = [C; CA; ...; CA^{k-1}]."""
    rows, M = [], system.C
    for _ in range(k):
        rows.append(M)
        M = M @ system.A
    return np.vstack(rows)


def obs_index(system: System, tol: float = 1e-9) -> int:
    """Observability index ell: smallest k with rank O_k = n (lag of the behavior)."""
    for k in range(1, system.n + 1):
        Ok = obsv(system, k)
        if np.linalg.matrix_rank(Ok, tol=tol * np.linalg.norm(Ok)) == system.n:
            return k
    raise AssertionError("system not observable")


def simulate(system: System, x0: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return w = (u, y) as array (T, q), samples w(t) = [u(t); y(t)]."""
    T = u.shape[0]
    x = x0.copy()
    y = np.empty((T, system.p))
    for t in range(T):
        y[t] = system.C @ x
        x = system.A @ x + system.B @ u[t]
    return np.hstack([u, y])


def toeplitz_TL(system: System, L: int) -> np.ndarray:
    """Impulse-response block Toeplitz T_L (pL x mL), D = 0."""
    p, m = system.p, system.m
    TL = np.zeros((p * L, m * L))
    markov = [system.C @ np.linalg.matrix_power(system.A, k) @ system.B for k in range(L)]
    for i in range(L):
        for j in range(i):
            TL[i * p:(i + 1) * p, j * m:(j + 1) * m] = markov[i - j - 1]
    return TL


def ss_basis(system: System, L: int, V: np.ndarray) -> np.ndarray:
    """Orthonormal basis of (V . B0)|_L from [I 0; T_L O_L], rows permuted to sample-major."""
    m, p, n, q = system.m, system.p, system.n, system.q
    OL, TL = obsv(system, L), toeplitz_TL(system, L)
    G = np.zeros((q * L, m * L + n))           # columns: (u(1..L), x0)
    for t in range(L):
        G[t * q:t * q + m, t * m:(t + 1) * m] = np.eye(m)
        G[t * q + m:(t + 1) * q, :m * L] = TL[t * p:(t + 1) * p]
        G[t * q + m:(t + 1) * q, m * L:] = OL[t * p:(t + 1) * p]
    G = np.kron(np.eye(L), V) @ G              # sample-wise normalization
    Q, _ = np.linalg.qr(G)
    return Q

# ---------------------------------------------------------------- data objects


def hankel(w: np.ndarray, L: int) -> np.ndarray:
    """H_L(w): qL x (T-L+1); column j stacks w(j), ..., w(j+L-1)."""
    T, q = w.shape
    return np.stack([w[j:j + L].reshape(-1) for j in range(T - L + 1)], axis=1)


def normalize(w: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Sample-wise product V . w = (V w(1), ..., V w(T)); makes ||V e(t)|| <= 1."""
    return w @ V.T


def V_box(eta: np.ndarray | float, q: int) -> np.ndarray:
    """Normalization for per-channel bounds |e_j(t)| <= eta_j: V = q^{-1/2} diag(1/eta_j)."""
    eta = np.broadcast_to(np.asarray(eta, dtype=float), (q,))
    return np.diag(1.0 / eta) / np.sqrt(q)


def eps_bar(L: int, T: int) -> float:
    """A priori noise bound ||F0|| <= ||E|| <= eps_bar := sqrt(L (T-L+1))."""
    return float(np.sqrt(L * (T - L + 1)))


@dataclass
class Estimate:
    """Dominant part of the SVD of H_L(wd): U1t, s = diag(S1t), V1t."""

    U1t: np.ndarray
    s: np.ndarray
    V1t: np.ndarray


def estimate(H: np.ndarray, d0: int) -> Estimate:
    """SVD H_L(wd) = [U1t U2t] diag(S1t, S2t) [V1t V2t]^T, keep d0 dominant triplets."""
    U, sv, Vt = np.linalg.svd(H, full_matrices=False)
    return Estimate(U[:, :d0], sv[:d0], Vt[:d0].T)


def orth_basis(H: np.ndarray, d: int) -> np.ndarray:
    """Orthonormal basis of the d-dim dominant column space of H."""
    U, _, _ = np.linalg.svd(H, full_matrices=False)
    return U[:, :d]

# ---------------------------------------------------------------- cone and gap


def coords(U1t: np.ndarray, W: np.ndarray):
    """Coordinates c := U1t^T w and residual r := w - U1t c; W has one point per column."""
    c = U1t.T @ W
    r = W - U1t @ c
    return c, r


def Gamma(s: np.ndarray, eps: float) -> np.ndarray:
    """Diagonal of Gamma_eps: eps^2 / (s_i^2 - eps^2); requires eps < s_d0."""
    assert eps < s[-1], "the quadratic description of the cone requires eps < s_d0"
    return eps ** 2 / (s ** 2 - eps ** 2)


def Q_eps(U1t: np.ndarray, s: np.ndarray, eps: float) -> np.ndarray:
    """Quadratic form of the cone: Q_eps := I - U1t U1t^T - U1t Gamma_eps U1t^T."""
    k = U1t.shape[0]
    return np.eye(k) - U1t @ U1t.T - (U1t * Gamma(s, eps)) @ U1t.T


def cone_value(U1t: np.ndarray, s: np.ndarray, eps: float, W: np.ndarray) -> np.ndarray:
    """w^T Q_eps w = ||r||^2 - sum_i eps^2 c_i^2 / (s_i^2 - eps^2), per column of W."""
    c, r = coords(U1t, W)
    return np.sum(r ** 2, axis=0) - Gamma(s, eps) @ c ** 2


def in_K(U1t, s, eps, W, tol: float = 1e-10) -> np.ndarray:
    """Membership in the cone K_eps: w^T Q_eps w <= tol ||w||^2."""
    return cone_value(U1t, s, eps, W) <= tol * np.sum(W ** 2, axis=0)


def in_Kgap(U1t, rho: float, W) -> np.ndarray:
    """Membership in the gap-based (circular) cone K^gap_rho: ||r|| <= rho ||w||."""
    _, r = coords(U1t, W)
    return np.linalg.norm(r, axis=0) <= rho * np.linalg.norm(W, axis=0)


def brute_force_value(U1t, s, eps, W) -> np.ndarray:
    """min_beta ||w - U1t S1t beta||^2 - eps^2 ||beta||^2 via the normal equations."""
    A = U1t * s
    M = A.T @ A - eps ** 2 * np.eye(A.shape[1])
    beta = np.linalg.solve(M, A.T @ W)
    res = W - A @ beta
    return np.sum(res ** 2, axis=0) - eps ** 2 * np.sum(beta ** 2, axis=0)


def gap_orth(Q0: np.ndarray, U1t: np.ndarray) -> float:
    """gap(Img Q0, Img U1t) = ||(I - U1t U1t^T) Q0||_2 (equal dimensions)."""
    return float(np.linalg.norm(Q0 - U1t @ (U1t.T @ Q0), 2))


def direction_sines(Q0: np.ndarray, U1t: np.ndarray) -> np.ndarray:
    """sin theta_i: w_i := Q0 (U1t^T Q0)^{-1} e_i is the element of B0|_L with c = e_i."""
    Wd = Q0 @ np.linalg.inv(U1t.T @ Q0)
    _, r = coords(U1t, Wd)
    return np.linalg.norm(r, axis=0) / np.linalg.norm(Wd, axis=0)


def column_sines(H0V1: np.ndarray, U1t: np.ndarray) -> np.ndarray:
    """sin angle(h_i, u~_i), h_i := i-th column of H_L(wd0) V1t."""
    perp = H0V1 - U1t * np.sum(H0V1 * U1t, axis=0)      # h_i - u~_i u~_i^T h_i
    return np.linalg.norm(perp, axis=0) / np.linalg.norm(H0V1, axis=0)


def alsalti_factor(q: int, L: int, d0: int) -> float:
    """Factor 8 sqrt(qL - d0) of the Alsalti et al. bound for d = L block rows."""
    return 8.0 * np.sqrt(q * L - d0)
