"""Metric forklift geometry and pose refinement in the tangent camera."""

import numpy as np
from scipy.special import expit

# Floor anchor, four wheels, two mast lights and two fork tips, in metres.
LANDMARKS = np.array(
    [
        [0, 0, 0],
        [-0.593, 0.465, 0.193],
        [-0.593, -0.465, 0.193],
        [0.358, -0.477, 0.226],
        [0.358, 0.477, 0.226],
        [0.30, 0.418, 2.543],
        [0.30, -0.418, 2.543],
        [1.866, 0.253, 0.100],
        [1.866, -0.253, 0.100],
    ]
)


def features(P):
    # Right and forward axes on the horizontal plane. Stable at nadir.
    z = P[:, 2, :3]
    u = P[:, 0, :3] - (P[:, 0, :3] * z).sum(1, keepdims=True) * z
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    right = np.arctan2(u[:, 1], u[:, 0])
    r = np.stack((np.cos(right), np.sin(right)), 1)
    ray = np.linalg.inv(P[:, :, :3]) @ np.array([56.0, 56.0, 1.0])
    C = -(np.linalg.inv(P[:, :, :3]) @ P[:, :, 3:])
    C = C[:, :, 0]
    t = (1.12 - C[:, 2]) / np.minimum(-0.015, ray[:, 2])
    ground = C + ray * t[:, None]
    # Project the local basis at the estimated centre. Covers oblique and rectified cameras.
    B = np.zeros((len(P), 4, 4))
    B[:, 0:2, 0] = r
    B[:, 0, 1] = -r[:, 1]
    B[:, 1, 1] = r[:, 0]
    B[:, 2, 2] = 1.0
    B[:, :3, 3] = ground
    B[:, 3, 3] = 1
    H = P @ B
    H = H / np.maximum(0.1, H[:, 2:, 3:])
    H[:, :2] -= 56 * H[:, 2:]
    H[:, :2, :3] *= 0.045
    H[:, 2, :3] *= 10
    feat = np.c_[
        H[:, :, :3].reshape(-1, 9),
        np.log(np.maximum(t, 1) / 10),
        z[:, 2],
        (C[:, 2] - 5.0),
    ].clip(-4, 4)
    return feat.astype("f"), right


def points(pose):
    x, y, a, lift = pose.T
    q = np.tile(LANDMARKS, (len(x), 1, 1))
    q[:, 7:9, 2] += lift[:, None]
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    px, py = q[:, :, 0].copy(), q[:, :, 1].copy()
    q[:, :, 0] = x[:, None] + px * c - py * s
    q[:, :, 1] = y[:, None] + px * s + py * c
    return q


def project(P, q):
    uv = q @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]
    return uv[:, :, :2] / np.maximum(0.05, uv[:, :, 2:])


def solve(P, raw, right):
    n = len(P)
    angle = right + np.arctan2(raw[:, 1], raw[:, 0])
    height = np.clip(raw[:, 2] * 0.2, -0.014, 0.268)
    uv = raw[:, 3:21].reshape(-1, 9, 2) * 28 + 56
    vis = expit(raw[:, 21:])
    pose = np.c_[np.zeros((n, 2)), angle, height]

    # Each labelled ray contributes two linear equations for the same XY translation.
    def shift():
        q = points(pose)
        homo = q @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]
        J = P[:, None, :2, :2] - uv[:, :, :, None] * P[:, None, 2:3, :2]
        r = uv * homo[:, :, 2:] - homo[:, :, :2]
        # Keys near the body have lower prediction variance than the fork tines.
        weights = np.c_[np.full(n, 1.6), 0.58 + 0.42 * vis]
        weights[:, 7:] *= 0.48
        weights[:, 5:7] *= 1.35
        A = J.reshape(n, -1, 2)
        b = r.reshape(n, -1, 1)
        AT = (J * weights[:, :, None, None]).reshape(n, -1, 2).transpose(0, 2, 1)
        return np.linalg.solve(AT @ A + 1e-6 * np.eye(2), AT @ b)[:, :, 0]

    pose[:, :2] = shift()
    uv0 = project(P, points(pose))
    pose[:, 2] += 0.001
    pose[:, :2] += shift()
    grad = (project(P, points(pose)) - uv0) * 1000.0
    delta = (grad * (uv - uv0)).sum((1, 2)) / ((grad**2).sum((1, 2)) + 750.0)
    pose[:, 2] = angle + np.clip(delta, -0.20, 0.20)
    pose[:, :2] += shift()
    err = np.linalg.norm(project(P, points(pose)) - uv, axis=2).mean(1)
    return pose, vis, err
