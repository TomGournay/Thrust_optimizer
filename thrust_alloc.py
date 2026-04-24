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
    l, residual = alloc.solve(tau, norm="L2")
    l, residual = alloc.solve(tau, norm="Linf")
    l, residual = alloc.solve(tau, norm="L2_bounded", l_min=-1, l_max=1)
"""

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.linalg import lstsq


DOF_NAMES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]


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


def auto_calibrate_alpha(
    T: np.ndarray,
    W_base: np.ndarray,
    norm: str = "L2_bounded",
    l_min: float = -1.0,
    l_max: float = 1.0,
    alpha_start: float = 0.01,
    alpha_step: float = 0.01,
    alpha_max: float = 5.0,
    backoff: float = 0.01,
) -> np.ndarray:
    """
    Calibrate alpha one DOF at a time.

    For each unit command tau_i, alpha_i is increased from alpha_start by alpha_step
    until one motor gain reaches the saturation limit |l| = max(|l_min|, |l_max|).
    The retained value is the previous step, i.e. alpha_hit - backoff.
    """
    saturation = max(abs(l_min), abs(l_max))
    alpha = np.full(6, alpha_start, dtype=float)

    print("\nAutomatic alpha calibration")
    print("-" * 55)

    for i, dof_name in enumerate(DOF_NAMES):
        tau_unit = np.zeros(6)
        tau_unit[i] = 1.0

        hit_alpha = None
        hit_peak = None

        alpha_value = alpha_start
        while alpha_value <= alpha_max + 1e-12:
            alpha_trial = np.full(6, alpha_start, dtype=float)
            alpha_trial[i] = round(alpha_value, 10)

            alloc_trial = ThrustAllocator(T, W_base * alpha_trial)
            solve_kwargs = {}
            if norm in ("L1", "L2_bounded"):
                solve_kwargs = {"l_min": l_min, "l_max": l_max}

            l_trial, _ = alloc_trial.solve(tau_unit, norm=norm, **solve_kwargs)
            peak = float(np.max(np.abs(l_trial)))

            if peak >= saturation - 1e-9:
                hit_alpha = alpha_trial[i]
                hit_peak = peak
                break

            alpha_value += alpha_step

        if hit_alpha is None:
            alpha[i] = alpha_max
            print(
                f"  {dof_name:>2}: no saturation reached up to alpha={alpha_max:.2f} "
                f"-> keep {alpha[i]:.2f}"
            )
            continue

        alpha[i] = max(alpha_start, hit_alpha - backoff)
        print(
            f"  {dof_name:>2}: saturation at alpha={hit_alpha:.2f} "
            f"(max|l|={hit_peak:.4f}) -> keep {alpha[i]:.2f}"
        )

    print(f"  Final alpha = {np.array2string(alpha, precision=2, suppress_small=True)}")
    return alpha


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
        print(f"  Target tau : {np.array2string(tau, precision=3, suppress_small=True)}")
        print(f"  Achieved  : {np.array2string(achieved, precision=4, suppress_small=True)}")
        print(f"  Residual  : {res:.6e}")
        print(f"  Motor gains l:"),
        for i, li in enumerate(l):
            bar = '#' * int(abs(li) * 20) if abs(li) < 5 else '#'*20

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

    def save_ardupilot_frame(self,
                            frame_name: str = "CUSTOM_6DOF",
                            output_path: str | None = None,
                            norm: str = "L2_bounded",
                            l_min: float = -1.0,
                            l_max: float = 1.0,
                            normalize: bool = True) -> str:
        """
        Solve one unit wrench per DOF, collect motor gains l into a (6, N) matrix,
        then export as ArduPilot add_motor_raw_6dof() calls.

        ArduPilot signature:
            add_motor_raw_6dof(motor, Roll, Pitch, Yaw, Throttle, Fx, Fy)
            i.e. DOF order: [Mx, My, Mz, Fz, Fx, Fy]

        Your tau order: [Fx, Fy, Fz, Mx, My, Mz]
        Reordering:     [ 3,  4,  5,  2,  0,  1]
        """
        AP_ORDER  = [3, 4, 5, 2, 0, 1]   # tau indices → ArduPilot param order
        AP_NAMES  = ["Roll ", "Pitch", "Yaw  ", "Thro ", "Fx   ", "Fy   "]

        N = self.n_motors

        # ── Solve one unit wrench per DOF → L_matrix shape (6, N) ──
        # L_matrix[i, :] = motor gains when DOF i is commanded = 1
        L_matrix = np.zeros((6, N))
        for i in range(6):
            tau_unit = np.zeros(6)
            tau_unit[i] = 1.0
            kwargs = {"l_min": l_min, "l_max": l_max} if norm in ("L1", "L2_bounded") else {}
            l, _ = self.solve(tau_unit, norm=norm, **kwargs)
            L_matrix[i, :] = l
            print(f"  DOF {DOF_NAMES[i]:>2} -> l = {np.array2string(l, precision=3, suppress_small=True)}")

        # ── Reorder rows to ArduPilot convention ───────────────────
        L_ap = L_matrix[AP_ORDER, :]    # (6, N): rows = [Mx,My,Mz,Fz,Fx,Fy]

        if normalize:
            col_max = np.max(np.abs(L_ap), axis=0)
            col_max[col_max == 0] = 1.0
            L_ap = L_ap / col_max

        # ── Build C++ snippet ──────────────────────────────────────
        upper = frame_name.upper()
        header = [
            f"    // Frame : {upper}",
            f"    // Rows  : {', '.join(AP_NAMES)}",
            f"    // Solved with norm={norm}, l_min={l_min}, l_max={l_max}",
            f"    //",
        ]
        lines = [
            f"    case SUB_FRAME_{upper}:",
            f'        _frame_class_string = "{upper}";',
        ]

        col_w = 14
        def fmt(v):
            if abs(v) < 1e-6:
                return "0.0f"

            s = f"{v:.4f}".rstrip("0").rstrip(".")
            if "." not in s:
                s += ".0"
            return f"{s}f"

        for i in range(N):
            values = L_ap[:, i]
            args = ", ".join(f"{fmt(v):<{col_w}}" for v in values)
            line = (
                f"        add_motor_raw_6dof("
                f"AP_MOTORS_MOT_{i+1:<3}, "
                f"{args}"
                f", {i+1});"
            )
            lines.append(line)

        lines.append("        break;")
        snippet = "\n".join(header + lines)
        print(f"\n{snippet}")

        if output_path:
            with open(output_path, "w") as f:
                f.write(snippet)
            print(f"\n  -> Written to {output_path}")

        return snippet 

# ──────────────────────────────────────────────
#  Main — demo with your geometry
# ──────────────────────────────────────────────
if __name__ == "__main__":

    a30, a45, a60 = np.radians(30), np.radians(45), np.radians(60)

    a30 = np.radians(30)
    a45 = np.radians(45)
    a60 = np.radians(60)

    #Coordonnees des 8 moteurs
    #Moteurs 1 à 4 sont les gros en bas, du premier au dernier quadrant du plan XY
    #Moteurs 5 à 8 sont les petits en haut, du premier au dernier quadrant du plan XY

    VECTORS = np.array([
        [ np.cos(a30),  -np.sin(a30),  0],
        [-np.cos(a30),  -np.sin(a30),  0],
        [-np.cos(a30),   np.sin(a30),  0],
        [ np.cos(a30),   np.sin(a30),  0],

        [ np.cos(a60)*np.cos(a45),   np.cos(a60)*np.cos(a45),  -np.sin(a60)],
        [-np.cos(a60)*np.cos(a45),   np.cos(a60)*np.cos(a45),  -np.sin(a60)],
        [-np.cos(a60)*np.cos(a45),  -np.cos(a60)*np.cos(a45),  -np.sin(a60)],
        [ np.cos(a60)*np.cos(a45),  -np.cos(a60)*np.cos(a45),  -np.sin(a60)],
    ])

    T100 = [4, 5, 6, 7]
    VECTORS[T100] *= 1.0

    #VECTORS = VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True)

    POSITIONS = np.array([
        [-155.599,  -189.366,   43.000 ],      #Pris au centre de l'anneau au niveau du centre de propulsion  M1 
        [ 185.599,  -189.366,   43.000 ],     #Pris au centre de l'anneau au niveau du centre de propulsion  M2 
        [ 185.599, 149.366,   43.000 ],    #Pris au centre de l'anneau au niveau du centre de propulsion  M3 
        [-155.599, 149.366,   43.000 ],     #Pris au centre de l'anneau au niveau du centre de propulsion  M4 
        [-135.294,  -138.606,   -207.167 ],      #Pris au centre de l'anneau au niveau du centre de propulsion  M5 
        [ 165.294,  -138.606,   -207.167 ],     #Pris au centre de l'anneau au niveau du centre de propulsion  M6 
        [ 166.217,  98.989,   -205.437 ],     #Pris au centre de l'anneau au niveau du centre de propulsion  M7 
        [-135.294,  98.606,   -207.167 ]      #Pris au centre de l'anneau au niveau du centre de propulsion  M8 
    ])

    G = np.array([5, -20, -41 ])
    POSITIONS -= G

    POSITIONS *= 1e-3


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

    alpha = auto_calibrate_alpha(
        T,
        W,
        norm="L2_bounded",
        l_min=-1.0,
        l_max=1.0,
        alpha_start=0.01,
        alpha_step=0.01,
        backoff=0.01,
    )
    print(f"Selected alpha  : {alpha}")

    W = W*alpha

    alloc = ThrustAllocator(T, W)

    # ── Test scenarios ──────────────────────────────────────────
    scenarios = {
        "Forward (Fx=1N)"     : np.array([1., 0., 0., 0., 0., 0.]),
        "Lateral (Fy=1N)"     : np.array([0., 1., 0., 0., 0., 0.]),
        "Heave (Fz=1N)"       : np.array([0., 0., 1., 0., 0., 0.]),
        "Roll"                : np.array([0., 0., 0., 1., 0., 0]),
        "Pitch"               : np.array([0., 0., 0., 0., 1., 0.]),
        "Yaw"                 : np.array([0., 0,  0,  0,  0,  1]),
    }

    norms = ["L2_bounded"]

    for name, tau in scenarios.items():
        print(f"\n{'#'*55}")
        print(f"# Scenario: {name}")
        for norm in norms:
            kwargs = {"l_min": -1.0, "l_max": 1.0} if norm in ("L1", "L2", "L2_bounded") else {}
            alloc.report(tau, norm=norm, **kwargs)

    alloc.save_ardupilot_frame("CUSTOM",
                                output_path="export/frame100.cpp",
                                norm="L2_bounded",
                                l_min=-1.0,
                                l_max=1.0,
                                normalize= False)
