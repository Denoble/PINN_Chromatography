"""Field error against a 200-cell finite-volume reference (the paper's cell count; limiter and time stepper are ours)."""
import numpy as np
import train_panache_torch as tp

def field(comp, t_in, c_in, N=200, T=600):
    L, v, eps, D, b = 25.0, 0.2507, 0.4, 8.7e-4, 0.1
    F = (1 - eps) / eps; H, p = (1.0, 1) if comp == 1 else (1.19, -1)
    dz = L / N; n = int(np.ceil(1 / min(0.3 * dz / v, 0.3 * dz**2 / D))); dt = 1 / n
    c, u, rows = np.zeros(N), np.zeros(N), [np.zeros(N)]
    for s in range(T):
        for i in range(n):
            cin = np.interp(s + i * dt, t_in, c_in)
            d = np.diff(np.r_[cin, c, c[-1]]); lo, hi = d[:-1], d[1:]
            face = np.r_[cin, c + 0.5 * np.where(lo * hi > 0, 2 * lo * hi / (lo + hi + 1e-300), 0)]
            u = u + dt * (-v * np.diff(face) / dz + D * np.diff(np.r_[0, np.diff(c), 0]) / dz**2)
            B = 1 + F * H - p * b * u
            c = 2 * u / (B + np.sqrt(np.maximum(B * B + 4 * p * b * u, 0)))
        rows.append(c)
    return (np.arange(N) + 0.5) / N, np.array(rows)

rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
for k in (1, 2):
    test = tp.load(f"sim_c{k}")[1]
    r = np.load(f"results/sim_c{k}_seed1234.npz")
    z, C = field(k, test["t"], test["cin"])
    P = np.array([np.interp(z, r["z"], row) for row in r["C"]])
    print(f"sim_c{k}: PINN field rel L2 {rel(P, C):.4f}; reference outlet vs workbook {rel(C[:, -1], test['cout']):.4f}")
