#Control library for the Thymio educational robot.

#Tracking a pre-calculated trajectory (A* output) based solely on the pose
#(x, y, theta) provided by the perception system (kalman filter).

from __future__ import annotations

from .controller import ControlCommand, PurePursuitConfig, PurePursuitController
from .geometry import (
    Pose,
    distance,
    # normalize,
    rotation_matrix,
    to_local_frame,
    # to_world_frame,
    wrap_to_pi,
    # wrap_to_pi_array,
)
# from .kinematics import DifferentialDrive, integrate_unicycle
from .kinematics import DifferentialDrive
from .trajectory import Projection, Trajectory

__all__ = [
    "ControlCommand",
    "DifferentialDrive",
    "Pose",
    "Projection",
    "PurePursuitConfig",
    "PurePursuitController",
    "Trajectory",
    "distance",
    # "integrate_unicycle",
    # "normalize",
    "rotation_matrix",
    "to_local_frame",
    # "to_world_frame",
    "wrap_to_pi",
    # "wrap_to_pi_array",
]

__version__ = "0.1.0"
