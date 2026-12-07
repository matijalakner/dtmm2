r"""Director between two Si pillars, vertical cross-section (Kara et al., Nat. Phys. 21, 1404 (2025), Fig. 1b,e).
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


def director_angle(top="air", defects=None, N=81, Nx=None):
    """X, Z, theta. air: defects=[(x1,z1),(x2,z2)] (+1/4 each, tied to TL / TR corner); water: [(x,z)] (1/2)."""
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
    best = None
    for nT in {np.floor((b - a) / (2 * np.pi)), np.ceil((b - a) / (2 * np.pi))}:
        P = np.zeros_like(X)                       # the two closest ways to share the turn between the top
        for s, vv, n in zip(sl, v, (0, nR, nT, nL)): P[s] = vv + n * np.pi   # corners: keep the cheaper one
        th = lu.solve(np.where(edge, P, 0.0).ravel()).reshape(X.shape) + S
        F = frank_energy(X, Z, th, d)
        if best is None or F < best[0]: best = (F, th)
    return X, Z, best[1]


def frank_energy(X, Z, th, defects=(), core=0.05):
    """F/K = 1/2 integral |grad theta|^2 dA, without `core` around the corners and defects (compare at equal N)."""
    dx, dz = X[0, 1] - X[0, 0], Z[1, 0] - Z[0, 0]
    g = sum(q ** 2 for f in (np.cos(2 * th), np.sin(2 * th)) for q in np.gradient(f, dz, dx)) / 4
    ok = np.zeros(X.shape, bool); ok[1:-1, 1:-1] = True
    for cx, cz in [(0, 0), (1, 0), *CORNERS, *defects]: ok &= np.hypot(X - cx, Z - cz) > core
    return 0.5 * g[ok].sum() * dx * dz


def interactive(N=61, sticks=25):
    """Drag the red defects anywhere; switch air / water (resets the defects). Jupyter: `%matplotlib widget`.
    While dragging only the moving parts are redrawn (blitting)."""
    import time
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.widgets import RadioButtons
    st = {"top": "air", "d": defaults("air"), "drag": None, "bg": None, "t": 0.0, "pending": False}
    fig, ax = plt.subplots(figsize=(6, 6.4)); fig.subplots_adjust(left=0.25)
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal", xticks=[], yticks=[])
    ax.plot([0, 1], [0, 0], "b.", ms=14)
    X, Z, _, _ = _grid(N, N); k = max(1, (N - 1) // (sticks - 1)); sub = np.s_[::k, ::k]
    cx, cz, h = X[sub].ravel(), Z[sub].ravel(), 0.4 * k / (N - 1)        # stick centres, half-length
    rods = LineCollection([], colors="0.2", lw=0.8)
    walls = [ax.plot([], [], "r--", lw=1)[0] for _ in CORNERS]
    dots, = ax.plot([], [], "r.", ms=16); top_line, = ax.plot([0, 1], [1, 1], lw=3)
    moving = [ax.add_collection(rods), top_line, *walls, dots, ax.title]
    # browser backends (Jupyter widget / nbagg) send a whole image per blit and queue them up: let them
    # merge redraws with draw_idle instead; desktop windows (Qt, Tk, ...) blit the moving parts only
    web = any(w in type(fig.canvas).__module__ for w in ("ipympl", "nbagg", "webagg"))
    for a in moving: a.set_animated(not web)

    def update():
        top, d = st["top"], st["d"]
        _, _, th = director_angle(top, d, N)
        t = th[sub].ravel(); ux, uz = h * np.cos(t), h * np.sin(t)
        rods.set_segments(np.stack([np.c_[cx - ux, cz - uz], np.c_[cx + ux, cz + uz]], 1))
        dots.set_data(*zip(*d))
        for w, c, p in zip(walls, CORNERS, d + [None]): w.set_data(*zip(p, c) if top == "air" else ([], []))
        ax.set_title(f"{top}: {'+1/4' if top == 'air' else '1/2'} at "
                     + ", ".join(f"({x:.2f}, {z:.2f})" for x, z in d)
                     + f"\nF/K = {frank_energy(X, Z, th, d):.2f}")

    def blit():
        c = fig.canvas
        if web or st["bg"] is None or not getattr(c, "supports_blit", False):
            for a in moving: a.set_animated(False)   # plain redraws from now on
            return c.draw_idle()
        c.restore_region(st["bg"])
        for a in moving: fig.draw_artist(a)
        c.blit(fig.bbox)

    def on_draw(e):  # after any full redraw (start, resize, mode switch): store background, draw moving parts
        if not moving[0].get_animated(): return
        st["bg"] = fig.canvas.copy_from_bbox(fig.bbox)
        for a in moving: fig.draw_artist(a)

    def press(e):
        if e.inaxes is ax:
            r = [np.hypot(x - e.xdata, z - e.ydata) for x, z in st["d"]]
            st["drag"] = int(np.argmin(r)) if min(r) < 0.06 else None

    def render():
        st["pending"] = False; st["t"] = time.perf_counter(); update(); blit()

    def move(e):  # at most ~40 updates per second, so mouse events can never pile up
        if st["drag"] is not None and e.inaxes is ax:
            st["d"][st["drag"]] = (min(max(e.xdata, 0), 1), min(max(e.ydata, 0), 1))
            if time.perf_counter() - st["t"] > 0.025: render()
            else: st["pending"] = True

    def release(e):
        st["drag"] = None
        if st["pending"]: render()

    def switch(t):
        st.update(top=t, d=defaults(t), drag=None, pending=False); top_line.set_color("0.6" if t == "air" else "tab:blue")
        update(); fig.canvas.draw_idle()

    radio = RadioButtons(fig.add_axes([0.02, 0.45, 0.18, 0.12]), ["air", "water"])
    radio.on_clicked(switch)
    for ev, f in [("draw_event", on_draw), ("button_press_event", press), ("motion_notify_event", move),
                  ("button_release_event", release)]: fig.canvas.mpl_connect(ev, f)
    fig._keep = radio  # keep the widget alive
    switch("air"); plt.show()
    return fig


if __name__ == "__main__":
    interactive()