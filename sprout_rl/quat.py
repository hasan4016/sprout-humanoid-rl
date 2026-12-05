"""Batched quaternion helpers (w, x, y, z order, like MuJoCo). Arrays broadcast over leading axes."""

from __future__ import annotations

import numpy as np


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v by quaternions q."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return rotate(conj(q), v)


def yaw_only(q: np.ndarray) -> np.ndarray:
    """The heading part of q: rotation about world z only."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = np.zeros_like(yaw)
    return np.stack([np.cos(yaw / 2), zero, zero, np.sin(yaw / 2)], -1)


def angle(q: np.ndarray) -> np.ndarray:
    """Rotation angle of q, in [0, pi]."""
    return 2.0 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def to_axis_angle(q: np.ndarray) -> np.ndarray:
    q = np.where(q[..., :1] < 0, -q, q)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, q[..., :1])
    scale = np.where(s > 1e-9, ang / np.maximum(s, 1e-9), 2.0)
    return q[..., 1:] * scale


def to_6d(q: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix, flattened (a continuous orientation encoding)."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
                     2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)


def ang_vel_from_quats(q: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity of a quaternion sequence (T, 4) by central differences."""
    if len(q) < 2:
        return np.zeros((len(q), 3))
    fwd = to_axis_angle(mul(q[1:], conj(q[:-1]))) / dt  # between consecutive frames
    w = np.zeros((len(q), 3))
    w[0], w[-1] = fwd[0], fwd[-1]
    w[1:-1] = 0.5 * (fwd[1:] + fwd[:-1])
    return w
