"""
ROV Thrust Allocator
====================
Minimise  ‖ W · (T·l − τ) ‖_p
          l ∈ ℝ^8  (motor gains, unconstrained or bounded)

Supported norms:
  "L2"   → weighted least-squares  (closed-form pseudo-inverse)
  "L1"   → weighted L1             (linear program)
  "Linf" → weighted L∞             (linear program)
  "L2_bounded" → L2 with box constraint on l (SLSQP)

Usage
-----
    alloc = ThrustAllocator(T_matrix, W_diag)
    l, residual = alloc.solve(tau, norm="L2")
    l, residual = alloc.solve(tau, norm="L1")
    l, residual = alloc.solve(tau, norm="Linf")
    l, residual = alloc.solve(tau, norm="L2_bounded", l_min=-1, l_max=1)
"""

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.linalg import lstsq


# ──────────────────────────────────────────────
#  Frame geometry
# ──────────────────────────────────────────────
def build_T_matrix(vectors: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """
    Build the 6×N thrust allocation matrix.
    vectors   : (N,3) unit direction of each motor thrust
    positions : (N,3) position of each motor in body frame [m]
    Returns T : (6,N)  rows = [Fx Fy Fz Mx My Mz]
    """
    n = len(vectors)
    T = np.zeros((6, n))
    for i in range(n):
        T[0:3, i] = vectors[i]
        T[3:6, i] = np.cross(positions[i], vectors[i])
    return T


# ──────────────────────────────────────────────
#  Allocator
# ──────────────────────────────────────────────
class ThrustAllocator:
    """
    Parameters
    ----------
    T : (6, N) allocation matrix
    W_diag : (6,) diagonal of weight matrix W
    """

    def __init__(self, T: np.ndarray, W_diag: np.ndarray):
        self.T = T                          # (6, N)
        self.W = np.diag(W_diag)            # (6, 6)
        self.W_diag = W_diag
        self.n_dof, self.n_motors = T.shape

    # ----------------------------------------------------------
    def solve(self, tau: np.ndarray, norm: str = "L2",
              l_min: float = -np.inf, l_max: float = np.inf,
              verbose: bool = False) -> tuple[np.ndarray, float]:
        """
        Solve  min ‖ W·(T·l − τ) ‖_norm   subject to l_min ≤ l ≤ l_max

        Parameters
        ----------
        tau   : (6,) desired wrench [Fx Fy Fz Mx My Mz]
        norm  : "L2" | "L1" | "Linf" | "L2_bounded"
        l_min : lower bound on motor gains (default -∞)
        l_max : upper bound on motor gains (default +∞)

        Returns
        -------
        l   : (N,) optimal motor gains
        res : scalar residual ‖ W·(T·l − τ) ‖_norm
        """
        tau = np.asarray(tau, dtype=float)
        b = self.W @ tau                    # (6,) weighted target

        if norm == "L2":
            return self._solve_L2(b, tau)
        elif norm == "L1":
            return self._solve_L1(b, tau, l_min, l_max)
        elif norm == "L2_anal":
            return self._solve_L2_anal(b, tau)
        elif norm == "L2_bounded":
            return self._solve_L2_bounded(b, tau, l_min, l_max)
        else:
            raise ValueError(f"Unknown norm '{norm}'. Choose: L2, L1")

    # ----------------------------------------------------------
    #  L2 — closed-form pseudo-inverse
    # ----------------------------------------------------------
    def _solve_L2(self, b, tau):
        # min ‖A·l − b‖₂  →  l* = A† b = (WᵀWᵀ...)
        # minimum-norm solution if underdetermined
        l, _, _, _ = lstsq(self.T, b)
        res = self._residual(l, b, ord=2)
        return l, res
    
    def _solve_L2_anal(self, b, tau):
        """
        Résout :
            min_l ||A l - b||_2^2

        Solution générale :
            l = A^+ b
        où A^+ est la pseudo-inverse de Moore-Penrose.
        """
        l = np.linalg.pinv(self.T) @ b
        res = self._residual(l, b, ord=2)
        return l, res
    
    # ----------------------------------------------------------
    #  L2 bounded — SLSQP with box constraints
    # ----------------------------------------------------------
    def _solve_L2_bounded(self, b, tau, l_min, l_max):
        # warm start with unconstrained L2
        l0, _ = self._solve_L2(b, tau)
        l0 = np.clip(l0, l_min, l_max)
 
        def objective(l):
            r = self.T @ l - b
            return 0.5 * r @ r
 
        def grad(l):
            return self.T.T @ (self.T @ l - b)
 
        bounds = [(l_min, l_max)] * self.n_motors
        res = minimize(objective, l0, jac=grad, method='SLSQP', bounds=bounds,
                       options={'ftol': 1e-12, 'maxiter': 1000})
        if not res.success:
            raise RuntimeError(f"L2_bounded failed: {res.message}")
        l = res.x
        residual = self._residual(l, b, ord=2)
        return l, residual


    # ----------------------------------------------------------
    def _residual(self, l, tau, ord):
        r = self.W @ (self.T @ l - tau)
        return float(np.linalg.norm(r, ord=ord))

    # ----------------------------------------------------------
    def report(self, tau, norm="L2", **kwargs):
        """Solve and pretty-print results."""
        l, res = self.solve(tau, norm=norm, **kwargs)
        achieved = self.T @ l
        print(f"\n{'='*55}")
        print(f"  Norm : {norm}")
        print(f"  Target  τ : {np.array2string(tau, precision=3, suppress_small=True)}")
        print(f"  Achieved  : {np.array2string(achieved, precision=4, suppress_small=True)}")
        print(f"  Residual  : {res:.6e}")
        print(f"  Motor gains l:"),
        for i, li in enumerate(l):
            bar = '█' * int(abs(li) * 20) if abs(li) < 5 else '█'*20

            # Couleurs ANSI
            GREEN = "\033[92m"
            RED   = "\033[91m"
            RESET = "\033[0m"

            if li >= 0:
                color = GREEN
                sign = '+'
            else:
                color = RED
                sign = '-'

            print(f"    M{i+1:d}  {sign}{abs(li):6.4f}  {color}{bar}{RESET}")
        return l, res


# ──────────────────────────────────────────────
#  Main — demo with your geometry
# ──────────────────────────────────────────────
if __name__ == "__main__":
    a30, a45, a60 = np.radians(30), np.radians(45), np.radians(60)

    #VECTORS = np.array([
    #    [ np.sin(a30), -np.cos(a30),  0],
    #    [ np.sin(a30),  np.cos(a30),  0],
    #    [-np.sin(a30),  np.cos(a30),  0],
    #    [-np.sin(a30), -np.cos(a30),  0],
    #    [ np.cos(a60)*np.cos(a45),  np.cos(a60)*np.cos(a45), -np.sin(a60)],
    #    [ np.cos(a60)*np.cos(a45), -np.cos(a60)*np.cos(a45), -np.sin(a60)],
    #    [-np.cos(a60)*np.cos(a45), -np.cos(a60)*np.cos(a45), -np.sin(a60)],
    #    [-np.cos(a60)*np.cos(a45),  np.cos(a60)*np.cos(a45), -np.sin(a60)],
    #])

    #T100 = [4, 5, 6, 7]
    #VECTORS[T100] *= 0.8


    VECTORS = np.array([
        [ 1,  0,  -1.0],   # M1
        [ 1.0,  1.0,  1.0],   # M2
        [ 1.0,  -1.0,  1.0],   # M3
        [-1, 0,  1.0],   # M4
        [-1.0, -1.0, -1.0],   # M5
        [-1.0, 1, -1.0],   # M6
    ])

    VECTORS = VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True)

    # POSITIONS = 0.001 * np.array([
    #     [ 156 +69,   84 +29,  -72 +57],
    #     [ 156 +69, -152 +29,  -72 +57],
    #     [-156 +69, -152 +29,  -72 +57],
    #     [-156 +69,   84 +29,  -72 +57],
        
    #     [ 101 +69,   97 +29, 168 + 57],
    #     [  97 +69, -169 +29, 168 + 57],
    #     [-101 +69, -167 +29, 168 + 57],
    #     [ -97 +69,   99 +29, 168 + 57],
    # ])

    CoM = np.array([69, 29, 57])
    # POSITIONS = 0.001 * np.array([
        # [ 156,  118,  -72],
        # [ 156, -118,  -72],
        # [-156, -118,  -72],
        # [-156,  118,  -72],
    #   
        # [ 101,   97, 168],
        # [  97, -167, 168],
        # [-101, -167, 168],
        # [ -97,   97, 168],
    # ])
    POSITIONS = 0.001 * np.array([
        [ 181.92,    0.00,  171.05],   # M1
        [ 181.92, -121.06, -120.84],   # M2
        [ 181.92,  120.84, -121.06],   # M3
        [-181.92,    0.00, -171.05],   # M4
        [-181.92, 121.06, 120.84],   # M5
        [-181.92, -121.06,  120.84],   # M6
    ])

    # POSITIONS += CoM

    # W: poids par DOF  [Fx Fy Fz Mx My Mz]
    # Forcer les couples à coûter plus cher → ratio translation/rotation
    T = build_T_matrix(VECTORS, POSITIONS)

    # W automatique de renormrlisation
    W = np.sum(np.abs(T), axis = 1)
    print(f"T matrix shape : {T.shape}")
    print(f"Rank           : {np.linalg.matrix_rank(T)}")
    s = np.linalg.svd(T, compute_uv=False)
    print(f"Condition number: {s[0]/s[-1]:.2f}")
    print(f"Axis maxima     : {W}")

    alpha = np.array([1, 1, 1, 1, 1, 1])
    W = W*alpha

    alloc = ThrustAllocator(T, W)

    # ── Test scenarios ──────────────────────────────────────────
    scenarios = {
        "Forward (Fx=1N)"     : np.array([1., 0., 0., 0., 0., 0.]),
        "Lateral (Fy=1N)"     : np.array([0., 1., 0., 0., 0., 0.]),
        "Heave (Fz=1N)"       : np.array([0., 0., 2., 0., 0., 0.]),
        "Yaw (Mz=0.1Nm)"      : np.array([0., 0., 0., 0., 0., 1]),
        "PitchTagrandmere"        : np.array([0., 0., 0., 0., 1., 0.]),
        "Rollsesmorts"            : np.array([0., 0, 0, 1, 0, 0]),
    }

    norms = ["L2_bounded"]

    for name, tau in scenarios.items():
        print(f"\n{'#'*55}")
        print(f"# Scenario: {name}")
        for norm in norms:
            kwargs = {"l_min": -1.0, "l_max": 1.0} if norm in ("L1", "L2", "L2_bounded") else {}
            alloc.report(tau, norm=norm, **kwargs)