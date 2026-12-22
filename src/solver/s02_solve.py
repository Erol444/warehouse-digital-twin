"""Tracks -> joint bundle adjustment (positions, small rotations, points).
Camera frame x right, y down, z down. World here = same axes (converted to Z-up on export)."""

import os

for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "3")
import pickle
import time

import numpy as np
from scipy.sparse import csr_matrix

from profiles import JOINT

t0 = time.time()
M = pickle.load(open("work/match2.pkl", "rb"))
P = M["pairs"]
Fpx = M["F"]
N = 36


def build(C, R, pairs, maxang=6):
    off = np.r_[0, np.cumsum([len(p) for p in M["p"]])]
    par = np.arange(off[-1])

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for (i, j), q in pairs.items():
        if q["k"] < 12:
            continue
        a, b = q["m"].T
        t = C[j] - C[i]
        t = t / np.linalg.norm(t)
        ra = M["r"][i][a] @ R[i]
        rb = M["r"][j][b] @ R[j]
        n = np.cross(ra, rb)
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        for x, y in zip(
            a[np.abs(n @ t) < np.radians(maxang)], b[np.abs(n @ t) < np.radians(maxang)]
        ):
            x, y = f(off[i] + x), f(off[j] + y)
            if x != y:
                par[y] = x
    g = {}

    for a in range(off[-1]):
        r = f(a)
        g.setdefault(r, []).append(a)
    T = []
    for r, l in g.items():
        if len(l) < 2:
            continue
        l = np.array(l)
        c = np.searchsorted(off, l, "right") - 1
        u, k = np.unique(c, return_index=True)
        if len(u) < 2 or len(l) > len(u) + 2:
            continue
        T.append((u, l[k] - off[u]))
    return T


def tri(C, R, T):
    X = np.zeros((len(T), 3))
    err = np.zeros(len(T))
    par = np.zeros(len(T))
    for n, (c, k) in enumerate(T):
        d = np.array([M["r"][a][b] @ R[a] for a, b in zip(c, k)])
        w = np.ones(len(c))
        for _ in range(2):
            Q = (np.eye(3) - d[:, :, None] * d[:, None]) * w[:, None, None]
            X[n] = np.linalg.lstsq(
                Q.sum(0), np.einsum("ijk,ik->j", Q, C[c]), rcond=None
            )[0]
            v = X[n] - C[c]
            l = np.linalg.norm(v, axis=1)
            w = 1 / np.maximum(l, 0.05) ** 2
        co = np.einsum("ij,ij->i", v, d) / np.maximum(l, 1e-9)
        err[n] = np.degrees(np.arccos(np.clip(co, -1, 1))).max()
        par[n] = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1))).max()
    return X, err, par


def rot(w):
    th = np.linalg.norm(w, axis=1)[:, None, None] + 1e-12
    k = w / th[:, 0]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def proj(V, f):
    r = np.hypot(V[:, 0], V[:, 1])
    th = np.arctan2(r, V[:, 2])
    return V[:, :2] * (f * th / np.maximum(r, 1e-9))[:, None]


def ba(C, w, X, ci, pi, uv, rotw=300.0, loss=1.5, nfev=25, prior=None):
    pr_i, pr_c, pr_w = prior if prior else (np.zeros(0, int), np.zeros((0, 3)), 0.0)
    nc = 6 * N + int(JOINT)  # optional shared equidistant focal length
    m = len(ci)

    def split(x):
        return (
            x[: 3 * N].reshape(N, 3),
            x[3 * N : 6 * N].reshape(N, 3),
            x[nc - 1] if JOINT else Fpx,
            x[nc:].reshape(-1, 3),
        )

    def res(x):
        C, w, f, X = split(x)
        V = np.einsum("ijk,ik->ij", rot(w)[ci], X[pi] - C[ci])
        return np.r_[
            (proj(V, f) - uv).ravel(),
            (w * rotw).ravel(),
            10 * C.mean(0),
            10 * (np.sqrt(((C - C.mean(0)) ** 2).sum(1).mean()) - 4),
            ((C[pr_i] - pr_c) * pr_w).ravel(),
        ]

    # block sparse jacobian by coloured finite differences
    def jac(x):
        C, w, f, X = split(x)
        h = 1e-6
        rows = []
        cols = []
        vals = []
        Rm = rot(w)[ci]
        V = np.einsum("ijk,ik->ij", Rm, X[pi] - C[ci])
        base = proj(V, f)
        r2 = np.arange(m) * 2
        for a in range(3):
            dV = Rm[:, :, a] * h
            g = (proj(V + dV, f) - base) / h
            for q in (0, 1):
                rows += [r2 + q, r2 + q]
                cols += [nc + 3 * pi + a, 3 * ci + a]
                vals += [g[:, q], -g[:, q]]
            w2 = w.copy()
            w2[:, a] += h
            g = (
                proj(np.einsum("ijk,ik->ij", rot(w2)[ci], X[pi] - C[ci]), f) - base
            ) / h
            for q in (0, 1):
                rows.append(r2 + q)
                cols.append(3 * N + 3 * ci + a)
                vals.append(g[:, q])
        # Equidistant projection is linear in focal length for a fixed ray.
        if JOINT:
            rows.append(np.arange(2 * m))
            cols.append(np.full(2 * m, nc - 1))
            vals.append(base.ravel() / f)
        o = 2 * m
        rows.append(o + np.arange(3 * N))
        cols.append(3 * N + np.arange(3 * N))
        vals.append(np.full(3 * N, rotw))
        o += 3 * N
        for a in range(3):
            rows.append(np.full(N, o + a))
            cols.append(3 * np.arange(N) + a)
            vals.append(np.full(N, 10 / N))
        d = C - C.mean(0)
        s = np.sqrt((d**2).sum(1).mean())
        rows.append(np.full(3 * N, o + 3))
        cols.append(np.arange(3 * N))
        vals.append((10 * d / (s * N)).ravel())
        k = 3 * len(pr_i)
        rows.append(o + 4 + np.arange(k))
        cols.append((3 * pr_i[:, None] + np.arange(3)).ravel())
        vals.append(np.full(k, float(pr_w)))
        return csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(o + 4 + k, len(x)),
        )

    # LM with Schur complement, Cauchy weights
    x = np.r_[C.ravel(), w.ravel(), [M["F"]] if JOINT else [], X.ravel()]
    lam = 1e-3

    def cost(r):
        e = (r[: 2 * m].reshape(-1, 2) ** 2).sum(1)
        return loss**2 * np.log1p(e / loss**2).sum() + (r[2 * m :] ** 2).sum()

    r = res(x)
    c0 = cost(r)
    for it in range(nfev):
        e = (r[: 2 * m].reshape(-1, 2) ** 2).sum(1)
        sw = np.sqrt(1 / (1 + e / loss**2))
        sw = np.r_[np.repeat(sw, 2), np.ones(len(r) - 2 * m)]
        Jm = jac(x).multiply(sw[:, None]).tocsr()
        rw = r * sw
        A = Jm[:, :nc]
        B = Jm[:, nc:]
        U = (A.T @ A).toarray()
        Wm = (A.T @ B).tocsr()
        Vb = (B.T @ B).tocoo()
        blk = np.zeros((len(X), 3, 3))
        ok = Vb.row // 3 == Vb.col // 3
        np.add.at(blk, (Vb.row[ok] // 3, Vb.row[ok] % 3, Vb.col[ok] % 3), Vb.data[ok])
        ga = A.T @ rw
        gb = B.T @ rw
        imp = False
        for _ in range(6):
            b2 = (
                blk
                + lam * np.einsum("ijj->ij", blk)[:, :, None] * np.eye(3)
                + 1e-9 * np.eye(3)
            )
            inv = np.linalg.inv(b2)
            n = np.arange(len(X))
            rr = (
                3 * n[:, None, None]
                + np.arange(3)[None, :, None]
                + np.zeros((1, 1, 3), int)
            ).ravel()
            cc = (
                3 * n[:, None, None]
                + np.arange(3)[None, None]
                + np.zeros((1, 3, 1), int)
            ).ravel()
            Vi = csr_matrix((inv.ravel(), (rr, cc)), shape=(3 * len(X),) * 2)
            WV = Wm @ Vi
            Sx = (
                U
                + lam * np.diag(np.diag(U))
                + 1e-9 * np.eye(nc)
                - (WV @ Wm.T).toarray()
            )
            da = np.linalg.solve(Sx, -(ga - WV @ gb))
            db = -(Vi @ (gb + Wm.T @ da))
            xn = x + np.r_[da, db]
            if JOINT and abs(xn[nc - 1] - Fpx) > 0.03 * Fpx:
                lam *= 6
                continue
            rn = res(xn)
            c1 = cost(rn)
            if c1 < c0:
                imp = True
                break
            lam *= 6
        if not imp:
            break
        done = (c0 - c1) < 1e-5 * c0
        x, r, c0 = xn, rn, c1
        lam = max(lam / 5, 1e-8)
        if done:
            break
    C, w, f, X = split(x)
    if JOINT:
        # Update the rays before the next triangulation and resection checks.
        M["F"] = float(f)
        for i, p in enumerate(M["p"]):
            delta = p - M["CX"]
            radius = np.hypot(*delta.T)
            theta = radius / f
            M["r"][i] = np.c_[
                delta * (np.sin(theta) / np.maximum(radius, 1e-6))[:, None],
                np.cos(theta),
            ]
        print("Joint BA shared focal length", float(f), flush=True)
    return C, w, X, np.linalg.norm(r[: 2 * m].reshape(-1, 2), axis=1)
