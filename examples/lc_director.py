r"""lc_director: director between two Si pillars, vertical cross-section (Kara et al., Nat. Phys. 21, 1404 (2025), Fig. 1b,e).
2D, one elastic constant: n = (cos th, 0, sin th), th = sum_j k_j arg(r - r_j) + psi, laplace(psi) = 0.
Pillars + wafer homeotropic (-1/4 in the bottom corners). top="air": homeotropic, two +1/4 (tied to the
top-left / top-right corner by a 90 deg wall when pulled into the bulk). top="water": planar, one half-turn
defect: on the top surface it is the "+1/2 point" (boojum) of Fig. 1e; in the bulk, where the winding is
measured all the way round, the same defect has winding -1/2 (the only half-integer the boundaries allow)."""
import functools
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu

H, CORNERS = np.pi / 2, [(0.0, 1.0), (1.0, 1.0)]
defaults = lambda top: list(CORNERS) if top == "air" else [(0.9, 1.0)]


@functools.lru_cache(maxsize=8)
def _grid(N, Nx):
    """Grid, boundary mask and LU of the 5-point Laplacian (boundary rows = identity), built once."""
    X, Z = np.meshgrid(np.linspace(0, 1, Nx), np.linspace(0, 1, N))
    i = np.arange(N * Nx).reshape(N, Nx); n = i[1:-1, 1:-1].ravel()
    edge = np.ones((N, Nx), bool); edge[1:-1, 1:-1] = False
    rows = np.concatenate([n, i[edge]] + [n] * 4)
    cols = np.concatenate([n, i[edge]] + [a.ravel() for a in (i[2:, 1:-1], i[:-2, 1:-1], i[1:-1, 2:], i[1:-1, :-2])])
    vals = np.concatenate([np.full(n.size, 4.0), np.ones(edge.sum()), -np.ones(4 * n.size)])
    return X, Z, edge, splu(sp.csc_matrix((vals, (rows, cols)), shape=(N * Nx,) * 2))


def director_angle(top="air", defects=None, N=81, Nx=None, defect=None, iters=None):
    """X, Z, theta. air: defects=[(x1,z1),(x2,z2)] (+1/4 each, tied to TL / TR corner); water: [(x,z)] (1/2).
    Old calls also work: top="homeotropic" -> "air", top="free" -> "water" (now with a planar water
    surface), defect=(k, (x, z)) -> defects=[(x, z)]; `iters` is ignored (the solve is direct)."""
    if isinstance(top, (int, np.integer)) and not isinstance(top, bool):   # old positional order: N first
        top, N = (defects or "free"), top; defects = None
    top = {"homeotropic": "air", "free": "water"}.get(top, top)
    if defect is not None: defects = [defect[1]]
    # a defect exactly on a wall would put its branch cut along that wall; keep it a hair inside instead
    d = [tuple(float(np.clip(q, 1e-7, 1 - 1e-7)) for q in p) for p in (defects or defaults(top))]
    if (top, len(d)) not in (("air", 2), ("water", 1)):
        raise ValueError('use top="air" with two defects or top="water" with one')
    X, Z, edge, lu = _grid(N, Nx or N)
    k = 0.25 if top == "air" else -0.5   # planar top + -1/4 corners leave exactly a half turn for the defect
    ties = CORNERS if top == "air" else [min(CORNERS, key=lambda c: np.hypot(c[0] - d[0][0], c[1] - d[0][1]))]
    S, want = np.zeros_like(X), {c: 0.0 for c in CORNERS}   # wanted psi jump in the top corners
    for (x, z), c in zip(d, ties):
        ux, uz = c[0] - x, c[1] - z; L = np.hypot(ux, uz)
        if top == "air" and L < 1e-5: want[c] += 2 * np.pi * k; continue   # +1/4 sits in its corner
        rx, rz = X - x, Z - z                                # arg with its branch cut towards the corner
        S += k * np.arctan2((ux * rz - uz * rx) / -L, (ux * rx + uz * rz) / -L)
    # psi = T - S on bottom, right, top, left (counter-clockwise); shift sides by n*pi so that the
    # bottom corners carry exactly -1/4 and the top corners turn as little as possible
    sl = [(0, slice(1, -1)), (slice(1, -1), -1), (-1, slice(-2, 0, -1)), (slice(-2, 0, -1), 0)]
    v = [T - S[s] for T, s in zip((H, 0.0, H if top == "air" else 0.0, np.pi), sl)]
    jump = lambda a, b: v[b][0] - v[a][-1]
    nR, nL = np.round((-H - jump(0, 1)) / np.pi), np.round((jump(3, 0) + H) / np.pi)
    a, b = jump(1, 2) - nR * np.pi - want[CORNERS[1]], jump(2, 3) + nL * np.pi - want[CORNERS[0]]
    f = (b - a) / (2 * np.pi)
    cands = {np.round(f)} if abs(f - np.floor(f) - 0.5) > 0.2 else {np.floor(f), np.ceil(f)}
    best = None
    for nT in cands:
        P = np.zeros_like(X)                       # the two closest ways to share the turn between the top
        for s, vv, n in zip(sl, v, (0, nR, nT, nL)): P[s] = vv + n * np.pi   # corners: keep the cheaper one
        th = lu.solve(np.where(edge, P, 0.0).ravel()).reshape(X.shape) + S
        F = frank_energy(X, Z, th, d) if len(cands) > 1 else 0.0
        if best is None or F < best[0]: best = (F, th)
    return X, Z, best[1]


def frank_energy(X, Z, th, defects=(), core=0.05):
    """F/K = 1/2 integral |grad theta|^2 dA, without `core` around the corners and defects (compare at equal N)."""
    dx, dz = X[0, 1] - X[0, 0], Z[1, 0] - Z[0, 0]
    g = sum(q ** 2 for f in (np.cos(2 * th), np.sin(2 * th)) for q in np.gradient(f, dz, dx)) / 4
    ok = np.zeros(X.shape, bool); ok[1:-1, 1:-1] = True
    for cx, cz in [(0, 0), (1, 0), *CORNERS, *defects]: ok &= np.hypot(X - cx, Z - cz) > core
    return 0.5 * g[ok].sum() * dx * dz


def plot(top="air", defects=None, N=61, sticks=25, ax=None):
    """Static picture of the director field (red: defects, blue: bottom -1/4 corners)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    d = defects or defaults(top)
    X, Z, th = director_angle(top, d, N)
    k = max(1, (N - 1) // (sticks - 1)); s = np.s_[::k, ::k]
    ax.quiver(X[s], Z[s], np.cos(th[s]), np.sin(th[s]), headwidth=0, headlength=0, headaxislength=0, pivot="mid")
    ax.plot([0, 1], [1, 1], lw=3, color="0.6" if top == "air" else "tab:blue")
    if top == "air":
        for p, c in zip(d, CORNERS): ax.plot(*zip(p, c), "r--", lw=1)
    ax.plot(*zip(*d), "r.", ms=14); ax.plot([0, 1], [0, 0], "b.", ms=14)
    ax.set(aspect="equal", xticks=[], yticks=[], xlim=(-0.03, 1.03), ylim=(-0.03, 1.03),
           title=f"{top}: F/K = {frank_energy(X, Z, th, d):.2f}")
    return ax
