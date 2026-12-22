"""Final calibration: strong upright edges -> guided BA -> resection check -> estimates.json"""

import json
import pickle
import time

import numpy as np
import s02_solve as S
from profiles import CFG

N = 36
M = S.M
P = M["pairs"]
rng = np.random.default_rng(2)
t0 = time.time()
# A coarse site plan rejects repeated shelving before triangulation.
from pathlib import Path

layout = json.loads(Path(__file__).with_name("layout.json").read_text())
C = np.array([layout[f"F{i:02}"] for i in range(N)]) * [1.0, -1.0, -1.0]
LM = {i: " (aisle landmark)" for i in (10, 16, 27)}
w = np.zeros((N, 3))
C = C - C.mean(0)
C *= 4 / np.sqrt((C**2).sum(1).mean())
li = np.array(sorted(LM), int)
prior = (li, C[li].copy(), 250.0) if LM else None  # sigma ~0.04 scene units per px


# seed tracks only from pairs whose direction agrees with the initial layout (drops aliased aisle pairs)
def agrees(k):
    d = C[k[1]] - C[k[0]]
    return P[k]["t"] @ d / np.linalg.norm(d) > np.cos(np.radians(CFG.agreement_deg))


P = {
    k: q for k, q in P.items() if agrees(k) and not (set(k) & set(LM))
}  # landmark-located cameras never feed the BA
raw = {k: dict(m=q["raw"], k=q["k"]) for k, q in P.items()}
for rnd, (ma, te, lo, src) in enumerate(
    [(6, 5, 4.0, P), (2.5, 2, 2.0, P), (0.8, 0.8, 1.0, raw), (0.4, 0.5, 0.7, raw)]
):
    R = S.rot(w)
    keep = {k: q for k, q in src.items() if q["k"] >= CFG.seed_support or rnd > 1}
    T = S.build(C, R, keep, ma * CFG.gate_scale)
    X, err, par = S.tri(C, R, T)
    ok = (
        (err < te * CFG.gate_scale)
        & (par > 3)
        & (X[:, 2] > C[:, 2].mean() - 1.5)
        & (X[:, 2] < C[:, 2].mean() + 1.6)
    )
    # two-view tracks from weak pairs are guesses: demand 3 views unless the pair itself is strong
    good = {(i, j) for i, j in P if P[i, j]["k"] >= CFG.pair_support}
    ok &= np.array([len(t[0]) > 2 or tuple(int(a) for a in t[0]) in good for t in T])
    T = [t for t, o in zip(T, ok) if o]
    X = X[ok]
    ci = np.concatenate([t[0] for t in T])
    ki = np.concatenate([t[1] for t in T])
    pi = np.repeat(np.arange(len(T)), [len(t[0]) for t in T])
    uv = np.array([M["p"][a][b] for a, b in zip(ci, ki)]) - M["CX"]
    C, w, X, e = S.ba(
        C,
        w,
        X,
        ci,
        pi,
        uv,
        loss=lo * CFG.loss_scale,
        rotw=CFG.rotation_weight,
        prior=prior,
    )
    print(
        f"round {rnd} pts {len(X)} obs {len(ci)} >=3view {sum(len(t[0]) > 2 for t in T)} med {np.median(e):.3f} p90 {np.percentile(e, 90):.2f}px z-spread {C[:, 2].std():.4f} t {time.time() - t0:.0f}",
        flush=True,
    )

# floor plane: densest low height, then a robust plane through it
z = X[:, 2]
zc = C[:, 2].mean()
lo = z[(z > zc + 0.5)]
h, b = np.histogram(lo, np.arange(lo.min(), lo.max(), 0.004))
print(
    "height modes (cam-relative)",
    [(round(b[a] - zc, 3), int(h[a])) for a in h.argsort()[::-1][:10]],
)
hs = np.convolve(h, np.ones(3), "same")
cand = np.flatnonzero(hs > 0.25 * hs.max())
f0 = b[cand.max()] + 0.002
A = np.c_[X[:, :2], np.ones(len(X))]
q = np.abs(z - f0) < 0.02
for _ in range(10):
    pl = np.linalg.lstsq(A[q], z[q], rcond=None)[0]
    q = np.abs(z - A @ pl) < 0.008
print("floor plane", pl.round(5), "support", q.sum(), "rms", np.std((z - A @ pl)[q]))
# world: X=x, Y=-y, Z=up; level to the plane; unit = mean camera height
n = np.array([pl[0], pl[1], -1.0])
n /= np.linalg.norm(n)  # up, expressed in the solve frame
xa = np.array([1.0, 0, 0]) - n[0] * n
xa /= np.linalg.norm(xa)
Q = np.stack([xa, np.cross(n, xa), n])
o = np.array([0, 0, pl[2]])
Cw = (C - o) @ Q.T
sc = 8.0 / Cw[:, 2].mean()  # arbitrary scale: 8 units camera height
Cw *= sc
Xw = (X - o) @ Q.T * sc
sh = np.r_[Cw[:, :2].mean(0), 0]
Cw -= sh
Xw -= sh
Rw = S.rot(w) @ Q.T[None]
# resection leave-one-camera-out: points triangulated from other cameras only
obs = [[] for _ in range(N)]
for a, b, c in zip(ci, pi, range(len(ci))):
    obs[a].append((b, c))
K = np.array(json.load(open("optics.json"))["K"], dtype=float)
K[0, 0] = K[1, 1] = M["F"]
out = []
cnt = np.bincount(ci[e < 1.5], minlength=N)
views = [t[0] for t in T]
Rot = S.rot(w)
for i in range(N):
    p3 = []
    r3 = []
    for b, c in obs[i]:
        cc, kk = T[b]
        if len(cc) < 3:
            continue
        m = cc != i
        d = np.array([M["r"][a][k] @ Rot[a] for a, k in zip(cc[m], kk[m])])
        G = np.eye(3) - d[:, :, None] * d[:, None]
        p3.append(
            np.linalg.lstsq(G.sum(0), np.einsum("ijk,ik->j", G, C[cc[m]]), rcond=None)[
                0
            ]
        )
        r3.append(M["r"][i][kk[~m][0]] @ Rot[i])
    dev = np.nan
    ni = 0
    if len(p3) >= 4:
        p3 = np.array(p3)
        r3 = np.array(r3)
        best = 0
        bc = None
        for _ in range(400):
            s = rng.choice(len(p3), 2, False)
            G = np.eye(3) - r3[s][:, :, None] * r3[s][:, None]
            c0 = np.linalg.lstsq(
                G.sum(0), np.einsum("ijk,ik->j", G, p3[s]), rcond=None
            )[0]
            v = p3 - c0
            co = np.einsum("ij,ij->i", v, r3) / np.linalg.norm(v, axis=1)
            k = co > np.cos(np.radians(0.6))
            if k.sum() > best:
                best = k.sum()
                bi = k
        if best >= 4:
            l = np.linalg.norm(p3[bi] - C[i], axis=1)
            G = (np.eye(3) - r3[bi][:, :, None] * r3[bi][:, None]) / l[
                :, None, None
            ] ** 2
            dev = (
                np.linalg.norm(
                    np.linalg.solve(G.sum(0), np.einsum("ijk,ik->j", G, p3[bi])) - C[i]
                )
                * sc
            )
            ni = int(best)
    nb = sorted(
        [
            (q["k"], (k[1] if k[0] == i else k[0]))
            for k, q in P.items()
            if i in k and q["k"] >= CFG.seed_support
        ],
        reverse=True,
    )[:4]
    conf = (
        "high"
        if (ni >= 25 and dev < 0.12 and cnt[i] >= 150)
        else "medium"
        if (ni >= 8 and dev < 0.5)
        else "low"
    )
    Hi = np.linalg.inv(np.c_[Rw[i][:, 0], Rw[i][:, 1], -Rw[i] @ Cw[i]])
    Hi /= Hi[2, 2]
    if i in LM:
        conf = "medium"
    pi_e = np.median(e[(ci == i)]) if (ci == i).any() else np.nan
    out.append(
        dict(
            cam=i,
            lens="equidistant",
            K=K.tolist(),
            D=[0, 0, 0, 0],
            C=Cw[i].round(5).tolist(),
            R=Rw[i].round(8).tolist(),
            H=Hi.tolist(),
            confidence=conf,
            basis=f"joint BA, {cnt[i]} inlier observations, median residual {pi_e:.2f}px; leave-one-out resection on {ni} multi-view points shifts {dev:.3f} units; linked to "
            + ",".join(f"F{b:02d}({a})" for a, b in nb)
            + (LM[i] if i in LM else ""),
        )
    )
    print(
        f"F{i:02d}",
        Cw[i].round(2),
        f"tilt {np.degrees(np.arccos(-Rw[i][2, 2])):.2f} yaw {np.degrees(np.arctan2(Rw[i][0, 1], Rw[i][0, 0])):.2f} obs {cnt[i]} loo {ni}/{dev:.3f} {conf}",
        nb,
    )
json.dump(out, open("estimates.json", "w"), indent=1)
pickle.dump(
    dict(C=Cw, R=Rw, X=Xw, ci=ci, pi=pi, uv=uv, e=e), open("work/calib.pkl", "wb")
)
print(time.ctime())
