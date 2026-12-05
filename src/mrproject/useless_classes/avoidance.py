"""Évitement local d'obstacles pour la boucle ``MOVE`` du main.

Deux états seulement, imbriqués dans l'état ``"MOVE"`` du main :

``FREE_COURSE``
    Suivi « pure pursuit » de la trajectoire globale.
``OBSTACLE_AVOIDANCE``
    Pivot à droite pour amener l'obstacle sur le flanc droit, puis suivi de ce
    flanc par régulateur proportionnel sur ``prox.horizontal[4]``.

Le retour au chemin ne mérite pas un troisième état : dès que l'avant est
dégagé et que l'abscisse curviligne a dépassé le point de réaccrochage, la
fonction rend la main au suivi nominal dans le même cycle.

Le module est volontairement sans effet de bord : il ne connaît ni
``tdmclient`` ni la caméra, ne bloque jamais, et retourne à chaque appel les
consignes moteur prêtes à être envoyées. Il ne dépend que de
:mod:`mrproject.thymio_control`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .thymio_control import DifferentialDrive, PurePursuitController, Trajectory

FREE_COURSE = "FREE_COURSE"
"""Suivi nominal de la trajectoire planifiée."""

OBSTACLE_AVOIDANCE = "OBSTACLE_AVOIDANCE"
"""Contournement local en cours."""

FRONT_STOP = 2200
"""``max(prox[1:4])`` au-delà duquel un obstacle est franc devant."""

FRONT_CLEAR = 900
"""``max(prox[1:4])`` en dessous duquel l'avant est considéré dégagé."""

SIDE_DETECT = 700
"""``prox[4]`` au-delà duquel l'obstacle est présent sur le flanc droit."""

SIDE_TARGET = 1600
"""Consigne de distance latérale visée sur ``prox[4]``."""

KP_SIDE = 0.002
"""Gain du régulateur latéral, en rad/s par unité de proximité."""

V_FOLLOW = 0.06
"""Vitesse linéaire pendant le suivi de contour, en m/s."""

D_REJOIN = 0.35
"""Marge de réaccrochage après le point de blocage, en mètres."""

T_AVOID_MAX = 15.0
"""Durée maximale d'un contournement avant arrêt, en secondes."""


@dataclass
class MoveContext:
    """État mémorisé entre deux cycles de la boucle ``MOVE``."""

    s_hit: float = 0.0
    """Abscisse curviligne du point de blocage, en mètres."""

    s_rejoin: float = 0.0
    """Abscisse curviligne visée pour le réaccrochage, en mètres."""

    t_avoid: float = 0.0
    """Horodatage d'entrée en contournement, en secondes monotones."""

    def reset(self) -> None:
        """Oublie tout contournement en cours."""
        self.s_hit = 0.0
        self.s_rejoin = 0.0
        self.t_avoid = 0.0


@dataclass(frozen=True)
class MoveOutput:
    """Consignes moteur et diagnostic d'un cycle de la boucle ``MOVE``."""

    left: int
    """Consigne ``motor.left.target``, dans ``[-500, 500]``."""

    right: int
    """Consigne ``motor.right.target``, dans ``[-500, 500]``."""

    move_state: str
    """État à réinjecter au cycle suivant."""

    finished: bool = False
    """Vrai lorsque le robot est arrivé et peut être arrêté."""

    failed: bool = False
    """Vrai lorsque le contournement a dépassé son garde-fou."""

    reason: str = ""
    """Motif lisible du cycle, utile pour les journaux."""

    @property
    def motor_targets(self) -> dict[str, list[int]]:
        """Dictionnaire directement acceptable par ``node.set_variables``."""
        return {
            "motor.left.target": [self.left],
            "motor.right.target": [self.right],
        }


def read_prox(values) -> tuple[float, float]:
    """Extrait ``(avant, flanc droit)`` de ``prox.horizontal``.

    ``values`` peut être une liste, un ``numpy.ndarray`` ou l'``ArrayCache``
    exposé par ``tdmclient`` : la conversion en liste évite de dépendre du
    comportement du découpage de ce dernier.
    """
    prox = list(values)
    return max(prox[1:4]), prox[4]


def move_step(
    pose_m,
    prox_values,
    traj: Trajectory,
    move_state: str,
    ctx: MoveContext,
    controller: PurePursuitController,
    drive: DifferentialDrive,
    now: float | None = None,
) -> MoveOutput:
    """Exécute un cycle de la boucle ``MOVE``.

    Parameters
    ----------
    pose_m:
        Pose courante ``(x, y, theta)`` en mètres et radians.
    prox_values:
        Mesures ``prox.horizontal`` du cycle.
    traj:
        Trajectoire globale, en mètres.
    move_state:
        ``FREE_COURSE`` ou ``OBSTACLE_AVOIDANCE``.
    ctx:
        Contexte persistant entre deux cycles.
    controller:
        Contrôleur de suivi nominal, partagé avec le main.
    drive:
        Géométrie du robot, pour convertir un twist en consignes Aseba.
    now:
        Horloge injectable, pour rendre les temporisations testables.

    Returns
    -------
    MoveOutput
        Consignes moteur et état à réinjecter au cycle suivant.
    """
    now = time.monotonic() if now is None else now
    front, side = read_prox(prox_values)
    if move_state == OBSTACLE_AVOIDANCE:
        return _avoid(pose_m, front, side, traj, ctx, controller, drive, now)
    return _free_course(pose_m, front, traj, ctx, controller, drive, now)


def _free_course(pose_m, front, traj, ctx, controller, drive, now) -> MoveOutput:
    """Suivi nominal, avec bascule en contournement sur obstacle frontal."""
    command = controller.compute(pose_m, traj)
    if command.finished:
        return _twist(0.0, 0.0, FREE_COURSE, drive, finished=True, reason="arrive")
    if front > FRONT_STOP:
        proj = traj.project(pose_m[:2])
        ctx.s_hit = proj.s
        ctx.s_rejoin = min(proj.s + D_REJOIN, traj.length)
        ctx.t_avoid = now
        return _twist(0.0, 0.0, OBSTACLE_AVOIDANCE, drive, reason="obstacle_frontal")
    return _twist(command.v, command.omega, FREE_COURSE, drive, reason="suivi_nominal")


def _avoid(pose_m, front, side, traj, ctx, controller, drive, now) -> MoveOutput:
    """Pivot à droite, suivi du flanc droit, puis retour au chemin."""
    if now - ctx.t_avoid > T_AVOID_MAX:
        return _twist(0.0, 0.0, OBSTACLE_AVOIDANCE, drive, failed=True, reason="timeout")

    if front > FRONT_STOP:
        return _twist(
            0.0, -drive.max_angular_speed, OBSTACLE_AVOIDANCE, drive, reason="pivot_droite"
        )

    proj = traj.project(pose_m[:2])
    if front < FRONT_CLEAR and proj.s >= ctx.s_rejoin:
        controller.reset()
        command = controller.compute(pose_m, traj, s_hint=ctx.s_rejoin)
        return _twist(
            command.v,
            command.omega,
            FREE_COURSE,
            drive,
            finished=command.finished,
            reason="retour_chemin",
        )

    if side < SIDE_DETECT:
        return _twist(V_FOLLOW, 0.0, OBSTACLE_AVOIDANCE, drive, reason="bord_perdu")

    omega = KP_SIDE * (side - SIDE_TARGET)
    return _twist(V_FOLLOW, omega, OBSTACLE_AVOIDANCE, drive, reason="suivi_contour")


def _twist(
    v, omega, move_state, drive, *, finished=False, failed=False, reason=""
) -> MoveOutput:
    """Convertit un twist ``(v, omega)`` en consignes Aseba saturées."""
    v, omega = drive.clamp_twist(v, omega)
    vl, vr = drive.wheel_speeds(v, omega)
    return MoveOutput(
        left=drive.aseba_speed(vl),
        right=drive.aseba_speed(vr),
        move_state=move_state,
        finished=finished,
        failed=failed,
        reason=reason,
    )
