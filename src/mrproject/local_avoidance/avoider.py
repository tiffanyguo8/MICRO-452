"""Machine à états d'évitement local d'obstacles pour le Thymio II.

Le planificateur global (A*) fournit une trajectoire nominale. Quand un obstacle
imprévu la bloque, ce module prend la main localement, contourne l'obstacle par
la gauche en longeant son profil, puis rejoint le chemin en aval du point de
blocage avant de rendre la main au suivi nominal.

Machine à états
---------------
``NORMAL_TRACKING``
    Suivi « pure pursuit » de la trajectoire globale.
``PIVOT_CLEAR``
    Rotation sur place vers la gauche pour amener l'obstacle sur le flanc droit.
``WALL_FOLLOWING``
    Suivi de contour par régulateur proportionnel sur ``prox.horizontal[4]``.
``REJOIN_PATH``
    Asservissement en position et en cap vers le point de réaccrochage.
``FAIL_SAFE_STOP``
    Arrêt moteur verrouillé, sur blocage persistant ou garde-fou dépassé.

Le module est volontairement sans effet de bord : il ne connaît ni ``tdmclient``
ni la caméra, ne bloque jamais, et retourne à chaque appel les consignes moteur
prêtes à être envoyées. Il ne dépend que de ``numpy`` et de
:mod:`mrproject.thymio_control`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..thymio_control import (
    DifferentialDrive,
    Pose,
    PurePursuitController,
    Trajectory,
    distance,
    wrap_to_pi,
)
from .config import AvoidanceConfig
from .sensors import ProximityReading


class AvoidState(str, Enum):
    """États de la FSM d'évitement local.

    Hérite de ``str`` pour s'afficher et se comparer directement aux états
    textuels déjà utilisés dans ``main.py`` (``"MOVE"``, ``"PLAN"``, ...).
    """

    NORMAL_TRACKING = "NORMAL_TRACKING"
    PIVOT_CLEAR = "PIVOT_CLEAR"
    WALL_FOLLOWING = "WALL_FOLLOWING"
    REJOIN_PATH = "REJOIN_PATH"
    FAIL_SAFE_STOP = "FAIL_SAFE_STOP"


@dataclass(frozen=True)
class AvoidanceOutput:
    """Consignes moteur et diagnostic pour un cycle de contrôle."""

    left: int
    """Consigne ``motor.left.target``, dans ``[-500, 500]``."""

    right: int
    """Consigne ``motor.right.target``, dans ``[-500, 500]``."""

    state: AvoidState
    """État de la FSM après ce cycle."""

    v: float
    """Vitesse linéaire équivalente, en m/s (0 en suivi de contour)."""

    omega: float
    """Vitesse angulaire équivalente, en rad/s (0 en suivi de contour)."""

    s_hit: float | None
    """Abscisse curviligne du point de blocage, en mètres."""

    s_rejoin: float | None
    """Abscisse curviligne visée pour le réaccrochage, en mètres."""

    rejoin_point: tuple[float, float] | None
    """Point de réaccrochage dans le repère monde, en mètres."""

    reason: str
    """Motif lisible du cycle, utile pour les journaux et les tests."""

    @property
    def motor_speeds(self) -> tuple[int, int]:
        """Couple ``(gauche, droite)`` en unités Aseba."""
        return self.left, self.right

    @property
    def motor_targets(self) -> dict[str, list[int]]:
        """Dictionnaire directement acceptable par ``node.set_variables``."""
        return {
            "motor.left.target": [self.left],
            "motor.right.target": [self.right],
        }

    @property
    def stopped(self) -> bool:
        """Vrai lorsque les deux roues sont à l'arrêt."""
        return self.left == 0 and self.right == 0


class LocalObstacleAvoider:
    """FSM d'évitement local, indépendante de la navigation globale.

    Parameters
    ----------
    config:
        Constantes de réglage. Par défaut :class:`AvoidanceConfig`.
    drive:
        Géométrie du robot, pour convertir un twist en consignes Aseba.
    controller:
        Contrôleur de suivi nominal. Un ``PurePursuitController`` par défaut.
    clock:
        Horloge monotone injectable, pour rendre les temporisations testables.

    Examples
    --------
    >>> avoider = LocalObstacleAvoider()
    >>> out = avoider.update((0.0, 0.0, 0.0), {"prox.horizontal": [0] * 7}, path)
    >>> out.state
    <AvoidState.NORMAL_TRACKING: 'NORMAL_TRACKING'>
    """

    def __init__(
        self,
        config: AvoidanceConfig | None = None,
        *,
        drive: DifferentialDrive | None = None,
        controller: PurePursuitController | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or AvoidanceConfig()
        self.drive = drive or DifferentialDrive()
        self._controller = controller or PurePursuitController()
        self._clock = clock or time.monotonic
        self._scale = 1e-3 if self.config.units == "mm" else 1.0
        self.reset()

    # ------------------------------------------------------------------
    # État exposé
    # ------------------------------------------------------------------
    @property
    def state(self) -> AvoidState:
        """État courant de la FSM."""
        return self._state

    @property
    def rejoin_point(self) -> tuple[float, float] | None:
        """Point de réaccrochage mémorisé, en mètres."""
        return self._rejoin_point

    def reset(self) -> None:
        """Ramène la FSM à ``NORMAL_TRACKING`` et oublie tout évitement."""
        self._state = AvoidState.NORMAL_TRACKING
        self._trajectory: Trajectory | None = None
        self._path_key: tuple[Any, ...] | None = None
        self._s_hit: float | None = None
        self._s_rejoin: float | None = None
        self._rejoin_point: tuple[float, float] | None = None
        self._s_hint_override: float | None = None
        self._last_s: float | None = None
        self._pivot_angle = 0.0
        self._follow_distance = 0.0
        self._follow_rotation = 0.0
        self._edge_lost_distance = 0.0
        self._state_elapsed = 0.0
        self._last_time: float | None = None
        self._prev_pose: Pose | None = None
        self._smoothed: ProximityReading | None = None
        self._controller.reset()

    # ------------------------------------------------------------------
    # Point d'entrée
    # ------------------------------------------------------------------
    def update(
        self,
        pose: ArrayLike,
        sensor_data: Any,
        global_path: Sequence[Sequence[float]] | Trajectory | None,
    ) -> AvoidanceOutput:
        """Exécute un cycle de la FSM.

        Parameters
        ----------
        pose:
            Pose courante ``(x, y, theta)`` issue du filtre de Kalman, dans
            l'unité déclarée par ``config.units`` (millimètres par défaut).
        sensor_data:
            Mesures de proximité : dictionnaire ``{"prox.horizontal": [...]}``,
            séquence de 7 entiers, ou :class:`ProximityReading`.
        global_path:
            Chemin nominal : liste de waypoints ``(x, y)`` dans la même unité
            que la pose, ou une :class:`Trajectory` déjà exprimée en mètres.

        Returns
        -------
        AvoidanceOutput
            Consignes moteur en unités Aseba et diagnostic du cycle.
        """
        now = self._clock()
        dt = 0.0 if self._last_time is None else now - self._last_time
        dt = min(max(dt, 0.0), self.config.max_dt)
        self._last_time = now
        self._state_elapsed += dt

        try:
            pose_m = self._parse_pose(pose)
        except ValueError as exc:
            return self._fail(f"pose_invalide: {exc}")

        try:
            reading = self._read_sensors(sensor_data)
        except ValueError as exc:
            return self._fail(f"capteurs_invalides: {exc}")

        dtheta = 0.0
        ds = 0.0
        if self._prev_pose is not None:
            dtheta = wrap_to_pi(pose_m[2] - self._prev_pose[2])
            ds = distance(pose_m[:2], self._prev_pose[:2])
        self._prev_pose = pose_m

        if self._state is AvoidState.FAIL_SAFE_STOP:
            return self._output(0, 0, 0.0, 0.0, "fail_safe_verrouille")

        try:
            trajectory = self._resolve_trajectory(global_path)
        except (TypeError, ValueError) as exc:
            return self._fail(f"chemin_invalide: {exc}")

        if self._state is AvoidState.NORMAL_TRACKING:
            return self._step_normal(pose_m, reading, trajectory)
        if self._state is AvoidState.PIVOT_CLEAR:
            return self._step_pivot(pose_m, reading, trajectory, dtheta, ds)
        if self._state is AvoidState.WALL_FOLLOWING:
            return self._step_wall(pose_m, reading, trajectory, dtheta, ds)
        return self._step_rejoin(pose_m, reading, trajectory)

    # ------------------------------------------------------------------
    # État 0 : suivi nominal
    # ------------------------------------------------------------------
    def _step_normal(
        self, pose: Pose, reading: ProximityReading, trajectory: Trajectory
    ) -> AvoidanceOutput:
        command = self._controller.compute(
            pose, trajectory, s_hint=self._s_hint_override
        )
        self._s_hint_override = None
        self._last_s = command.s

        if command.finished:
            return self._output(0, 0, 0.0, 0.0, "arrive")

        if reading.front_max > self.config.threshold_front_collision:
            return self._enter_pivot(pose, trajectory, "collision_frontale")

        left, right = self._twist_to_units(command.v, command.omega)
        return self._output(left, right, command.v, command.omega, "suivi_nominal")

    def _enter_pivot(
        self, pose: Pose, trajectory: Trajectory, reason: str
    ) -> AvoidanceOutput:
        """Mémorise le point de blocage et bascule en ``PIVOT_CLEAR``."""
        projection = trajectory.project(pose[:2], s_hint=self._last_s)
        self._s_hit = projection.s
        self._s_rejoin = min(projection.s + self.config.d_safe, trajectory.length)
        self._rejoin_point = tuple(
            float(value) for value in trajectory.point_at(self._s_rejoin)
        )
        self._pivot_angle = 0.0
        self._follow_distance = 0.0
        self._follow_rotation = 0.0
        self._edge_lost_distance = 0.0
        self._state = AvoidState.PIVOT_CLEAR
        self._state_elapsed = 0.0
        return self._output(0, 0, 0.0, 0.0, reason)

    # ------------------------------------------------------------------
    # État 1 : dégagement frontal
    # ------------------------------------------------------------------
    def _step_pivot(
        self,
        pose: Pose,
        reading: ProximityReading,
        trajectory: Trajectory,
        dtheta: float,
        ds: float,
    ) -> AvoidanceOutput:
        cfg = self.config
        self._pivot_angle += abs(dtheta)

        if self._pivot_angle > cfg.max_pivot_angle:
            return self._fail("rotation_complete_sans_deagement")
        if self._state_elapsed > cfg.timeout_pivot:
            return self._fail("timeout_pivot")

        if (
            reading.front_max < cfg.threshold_front_clear
            and reading.side_right > cfg.threshold_side_detect
        ):
            self._state = AvoidState.WALL_FOLLOWING
            self._state_elapsed = 0.0
            self._follow_distance = 0.0
            self._follow_rotation = 0.0
            self._edge_lost_distance = 0.0
            return self._step_wall(pose, reading, trajectory, dtheta, ds)

        return self._output(-cfg.v_pivot, cfg.v_pivot, 0.0, 0.0, "pivot_gauche")

    # ------------------------------------------------------------------
    # État 2 : suivi de contour
    # ------------------------------------------------------------------
    def _step_wall(
        self,
        pose: Pose,
        reading: ProximityReading,
        trajectory: Trajectory,
        dtheta: float,
        ds: float,
    ) -> AvoidanceOutput:
        cfg = self.config
        self._follow_distance += ds
        self._follow_rotation += abs(dtheta)

        if self._follow_distance > cfg.max_follow_distance:
            return self._fail("distance_contour_depassee")
        if self._follow_rotation > cfg.max_follow_rotation:
            return self._fail("boucle_fermee_detectee")
        if self._state_elapsed > cfg.timeout_follow:
            return self._fail("timeout_contour")

        front_val = reading.front_max
        side_val = reading.side_right

        if front_val > cfg.threshold_front_obstacle:
            self._edge_lost_distance = 0.0
            left = -cfg.v_pivot
            right = cfg.v_pivot
            reason = "pivot_prioritaire"
        elif side_val < cfg.threshold_side_detect:
            self._edge_lost_distance += ds
            if self._edge_lost_distance > cfg.edge_loss_distance:
                projection = trajectory.project(
                    pose[:2],
                    s_hint=self._s_hit,
                    back=cfg.rejoin_search_back,
                    ahead=cfg.rejoin_search_ahead,
                )
                tangent = trajectory.heading_at(projection.s)
                alignment = wrap_to_pi(pose[2] - tangent)
                if abs(alignment) <= cfg.edge_align_tolerance:
                    self._state = AvoidState.REJOIN_PATH
                    self._state_elapsed = 0.0
                    return self._step_rejoin(pose, reading, trajectory)
                delta_v = float(
                    np.clip(
                        cfg.kp_edge * alignment,
                        -cfg.v_edge_turn,
                        cfg.v_edge_turn,
                    )
                )
                left = cfg.v_cruise + delta_v
                right = cfg.v_cruise - delta_v
                reason = "coin_convexe_virage_droite"
            else:
                left = cfg.v_cruise
                right = cfg.v_cruise
                reason = "bord_perdu"
        else:
            self._edge_lost_distance = 0.0
            error = cfg.target_prox_side - side_val
            delta_v = cfg.kp_side * error
            left = cfg.v_cruise + delta_v
            right = cfg.v_cruise - delta_v
            reason = "suivi_contour"

        if self._should_rejoin(pose, trajectory, front_val):
            self._state = AvoidState.REJOIN_PATH
            self._state_elapsed = 0.0
            return self._step_rejoin(pose, reading, trajectory)

        return self._output(
            self._clamp_unit(left), self._clamp_unit(right), 0.0, 0.0, reason
        )

    def _should_rejoin(
        self, pose: Pose, trajectory: Trajectory, front_val: float
    ) -> bool:
        """Vrai si le robot a dépassé l'abscisse de dégagement, l'avant libre."""
        if self._s_hit is None or self._s_rejoin is None:
            return False
        if front_val >= self.config.threshold_front_clear:
            return False
        projection = trajectory.project(
            pose[:2],
            s_hint=self._s_hit,
            back=self.config.rejoin_search_back,
            ahead=self.config.rejoin_search_ahead,
        )
        return projection.s >= self._s_rejoin

    # ------------------------------------------------------------------
    # État 3 : réaccrochage
    # ------------------------------------------------------------------
    def _step_rejoin(
        self, pose: Pose, reading: ProximityReading, trajectory: Trajectory
    ) -> AvoidanceOutput:
        cfg = self.config

        if reading.front_max > cfg.threshold_front_collision:
            return self._enter_pivot(pose, trajectory, "collision_pendant_retour")
        if self._state_elapsed > cfg.timeout_rejoin:
            return self._fail("timeout_retour")
        if self._rejoin_point is None or self._s_rejoin is None:
            return self._fail("cible_de_retour_absente")

        target = np.asarray(self._rejoin_point, dtype=float)
        delta = target - np.asarray(pose[:2], dtype=float)
        remaining = float(np.linalg.norm(delta))
        tangent = trajectory.heading_at(self._s_rejoin)
        heading_error = wrap_to_pi(pose[2] - tangent)

        if remaining < cfg.epsilon_dist and abs(heading_error) < cfg.epsilon_theta:
            self._state = AvoidState.NORMAL_TRACKING
            self._state_elapsed = 0.0
            self._s_hint_override = self._s_rejoin
            self._s_hit = None
            self._s_rejoin = None
            self._rejoin_point = None
            self._controller.reset()
            return self._step_normal(pose, reading, trajectory)

        error = wrap_to_pi(math.atan2(float(delta[1]), float(delta[0])) - pose[2])
        omega = float(
            np.clip(
                cfg.kp_heading * error,
                -self.drive.max_angular_speed,
                self.drive.max_angular_speed,
            )
        )
        v = self._rejoin_speed * max(0.0, math.cos(error))
        v, omega = self.drive.clamp_twist(v, omega)
        left, right = self._twist_to_units(v, omega)
        return self._output(left, right, v, omega, "retour_chemin")

    # ------------------------------------------------------------------
    # État 4 : sécurité
    # ------------------------------------------------------------------
    def _fail(self, reason: str) -> AvoidanceOutput:
        """Verrouille la FSM en ``FAIL_SAFE_STOP``, moteurs à l'arrêt."""
        self._state = AvoidState.FAIL_SAFE_STOP
        self._state_elapsed = 0.0
        return self._output(0, 0, 0.0, 0.0, reason)

    # ------------------------------------------------------------------
    # Conversions et validation
    # ------------------------------------------------------------------
    @property
    def _rejoin_speed(self) -> float:
        """Vitesse de retour en m/s, dérivée de ``config.v_rejoin``."""
        return (
            self.drive.max_wheel_speed
            * self.config.v_rejoin
            / self.config.max_motor_unit
        )

    def _clamp_unit(self, value: float) -> int:
        limit = self.config.max_motor_unit
        return int(round(max(-limit, min(limit, value))))

    def _twist_to_units(self, v: float, omega: float) -> tuple[int, int]:
        """Convertit un twist ``(v, omega)`` en consignes Aseba saturées."""
        left, right = self.drive.wheel_speeds(v, omega)
        return (
            self.drive.aseba_speed(left, max_unit=self.config.max_motor_unit),
            self.drive.aseba_speed(right, max_unit=self.config.max_motor_unit),
        )

    def _parse_pose(self, pose: ArrayLike) -> Pose:
        values = np.asarray(pose, dtype=float).reshape(-1)
        if values.size < 3:
            raise ValueError(f"pose de taille {values.size}, attendu 3")
        x, y, theta = (float(values[0]), float(values[1]), float(values[2]))
        if not all(math.isfinite(value) for value in (x, y, theta)):
            raise ValueError("pose non finie")
        return (x * self._scale, y * self._scale, wrap_to_pi(theta))

    def _read_sensors(self, sensor_data: Any) -> ProximityReading:
        reading = ProximityReading.from_payload(sensor_data)
        self._smoothed = reading.smoothed(self._smoothed, self.config.prox_smoothing)
        return self._smoothed

    def _resolve_trajectory(
        self, global_path: Sequence[Sequence[float]] | Trajectory | None
    ) -> Trajectory:
        """Construit la trajectoire une seule fois par chemin distinct."""
        if global_path is None:
            raise ValueError("aucun chemin global fourni")
        if isinstance(global_path, Trajectory):
            return global_path

        points = np.asarray(global_path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"chemin de forme {points.shape}, attendu (N, 2)")

        key = (
            len(points),
            float(points[0, 0]),
            float(points[0, 1]),
            float(points[-1, 0]),
            float(points[-1, 1]),
            float(points.sum()),
        )
        if key != self._path_key or self._trajectory is None:
            self._trajectory = Trajectory(points * self._scale)
            self._path_key = key
            self._last_s = None
        return self._trajectory

    def _output(
        self, left: int, right: int, v: float, omega: float, reason: str
    ) -> AvoidanceOutput:
        return AvoidanceOutput(
            left=left,
            right=right,
            state=self._state,
            v=v,
            omega=omega,
            s_hit=self._s_hit,
            s_rejoin=self._s_rejoin,
            rejoin_point=self._rejoin_point,
            reason=reason,
        )
