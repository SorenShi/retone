"""Quaternion helpers. Convention everywhere: (w, x, y, z), body-to-world."""
from __future__ import annotations

import math

import numpy as np


def qnorm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = qnorm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return qmat(q) @ np.asarray(v, dtype=np.float64)


def qrot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return qmat(q).T @ np.asarray(v, dtype=np.float64)


def yaw_of(q: np.ndarray) -> float:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])


def heading_quat(q: np.ndarray) -> np.ndarray:
    return yaw_quat(yaw_of(q))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = qnorm(a); b = qnorm(b)
    d = float(np.dot(a, b))
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        return qnorm(a + t * (b - a))
    th = math.acos(max(-1.0, min(1.0, d)))
    return (math.sin((1.0 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Rotation angle (rad) of a^-1 b."""
    d = abs(float(np.dot(qnorm(a), qnorm(b))))
    return 2.0 * math.acos(max(-1.0, min(1.0, d)))


def tilt_error(q: np.ndarray, q_ref: np.ndarray) -> float:
    """Angle (rad) between the gravity directions seen in the two body frames (yaw-free)."""
    g = np.array([0.0, 0.0, -1.0])
    a = qrot_inv(q, g); b = qrot_inv(q_ref, g)
    return math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)
