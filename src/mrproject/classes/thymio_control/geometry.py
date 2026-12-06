# Geometric primitives provided by the control library.

# Coordinate system convention (standard Cartesian coordinate system):

# 'x' to the right, 'y' upward;
# 'theta' is the robot's angle relative to the 'x' axis, in radians,
#   positive in the trigonometric sense (counterclockwise).

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vec2 = NDArray[np.float64]
Pose = tuple[float, float, float]


def wrap_to_pi(angle: float) -> float:
    # Ramène un angle dans l'intervalle ']-pi, pi]'.
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def rotation_matrix(theta: float) -> NDArray[np.float64]:
    # Matrice de rotation 2D d'angle 'theta'.
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)

def to_local_frame(point: ArrayLike, pose: Pose) -> Vec2:
    # Exprime un point du repère monde dans le repère du robot.
    x, y, theta = pose
    delta = np.asarray(point, dtype=float) - np.array([x, y], dtype=float)
    return rotation_matrix(theta).T @ delta

def distance(a: ArrayLike, b: ArrayLike) -> float:
    # Distance euclidienne entre deux points 2D.
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))

