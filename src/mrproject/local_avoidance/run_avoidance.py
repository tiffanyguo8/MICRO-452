"""Exécutable de test terrain de l'évitement local.

Ce script est un « main » autonome : il se connecte au Thymio, lit
``prox.horizontal``, fait tourner :class:`LocalObstacleAvoider` à la fréquence
des capteurs et envoie les consignes moteur. Il ne dépend ni de la caméra, ni
d'A*, ni du filtre de Kalman : la pose est reconstruite par odométrie à partir
des vitesses de roues mesurées.

Deux usages
-----------
Sur le robot ::

    python -m mrproject.local_avoidance.run_avoidance

Sans robot, contre un mur virtuel ::

    python -m mrproject.local_avoidance.run_avoidance --simulate

Le chemin nominal est, par défaut, une ligne droite de ``--path-length`` mètres
devant la pose de départ supposée ``(0, 0, 0)``. Un fichier de waypoints peut
être fourni avec ``--path`` (une ligne ``x,y`` par point, en mètres).

Le script n'écrit aucun fichier et ne modifie aucun module existant.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..thymio_control import (
    DifferentialDrive,
    Pose,
    integrate_unicycle,
    wrap_to_pi,
)
from .avoider import AvoidState, LocalObstacleAvoider
from .config import AvoidanceConfig
from .sensors import ProximityReading

PROX_MAX = 4500.0
"""Valeur brute correspondant à un contact, pour le modèle de simulation."""

PROX_RANGE = 0.12
"""Portée approximative d'un capteur de proximité Thymio, en mètres."""

SENSOR_ANGLES_DEG = (65.0, 35.0, 0.0, -35.0, -65.0, -140.0, 140.0)
"""Orientation de chaque capteur dans le repère robot (positif = gauche)."""


# ----------------------------------------------------------------------
# Conversions
# ----------------------------------------------------------------------
def aseba_to_wheel_speed(
    unit: float, *, max_unit: int = 500, max_wheel_speed: float = 0.20
) -> float:
    """Convertit une consigne ou une mesure Aseba en vitesse de roue, en m/s.

    Inverse de :meth:`mrproject.thymio_control.DifferentialDrive.aseba_speed`.
    """
    if max_unit <= 0:
        raise ValueError("max_unit doit être strictement positif")
    ratio = max(-1.0, min(1.0, float(unit) / max_unit))
    return ratio * max_wheel_speed


def _scalar(value: Any) -> float:
    """Extrait un flottant d'un scalaire, d'une liste ou d'un ``ArrayCache``."""
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(value[0])
    except (TypeError, IndexError, KeyError):
        return 0.0


# ----------------------------------------------------------------------
# Chemin nominal
# ----------------------------------------------------------------------
def load_path(path: Path | None, *, length: float) -> list[tuple[float, float]]:
    """Charge un fichier de waypoints, ou synthétise une ligne droite.

    Parameters
    ----------
    path:
        Fichier texte ``x,y`` par ligne (les lignes vides et ``#`` sont
        ignorées), en mètres. ``None`` pour synthétiser le chemin.
    length:
        Longueur de la ligne droite synthétique, en mètres.
    """
    if path is None:
        if length <= 0.0:
            raise ValueError("length doit être strictement positif")
        return [(0.0, 0.0), (float(length), 0.0)]

    points: list[tuple[float, float]] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(";", ",").replace("\t", ",").split(",")
        if len(parts) != 2:
            parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"{path}:{number} : attendu 'x,y', reçu {raw!r}")
        points.append((float(parts[0]), float(parts[1])))

    if len(points) < 2:
        raise ValueError(f"{path} : au moins deux waypoints sont nécessaires")
    return points


# ----------------------------------------------------------------------
# Monde virtuel
# ----------------------------------------------------------------------
Segment = tuple[tuple[float, float], tuple[float, float]]


def ray_segment_distance(
    origin: tuple[float, float], angle: float, segment: Segment
) -> float:
    """Distance d'intersection entre un rayon et un segment, ou ``inf``."""
    ox, oy = origin
    dx, dy = math.cos(angle), math.sin(angle)
    (ax, ay), (bx, by) = segment
    ex, ey = bx - ax, by - ay
    det = -dx * ey + ex * dy
    if abs(det) < 1e-12:
        return math.inf
    t = (-(ax - ox) * ey + ex * (ay - oy)) / det
    u = (dx * (ay - oy) - dy * (ax - ox)) / det
    if t > 0.0 and 0.0 <= u <= 1.0:
        return t
    return math.inf


@dataclass(frozen=True)
class VirtualWorld:
    """Monde 2D minimal : des segments d'obstacle et un modèle de capteurs."""

    segments: tuple[Segment, ...]

    def read(self, pose: Pose) -> ProximityReading:
        """Mesures de proximité synthétiques pour la pose donnée."""
        values: list[float] = []
        for angle_deg in SENSOR_ANGLES_DEG:
            angle = pose[2] + math.radians(angle_deg)
            distance = min(
                (ray_segment_distance(pose[:2], angle, seg) for seg in self.segments),
                default=math.inf,
            )
            if math.isinf(distance) or distance >= PROX_RANGE:
                values.append(0.0)
            else:
                values.append(round(PROX_MAX * (1.0 - distance / PROX_RANGE)))
        return ProximityReading(tuple(values))


def default_world() -> VirtualWorld:
    """Mur vertical à ``x = 1 m``, traversant la trajectoire nominale."""
    return VirtualWorld((((1.0, -0.6), (1.0, 0.6)),))


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
class _SimClock:
    """Horloge virtuelle, pour que les temporisations soient déterministes."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass(frozen=True)
class SimResult:
    """Trace d'une exécution simulée."""

    steps: int
    final_state: AvoidState
    final_pose: Pose
    states_seen: tuple[AvoidState, ...]
    reason: str

    @property
    def rejoined(self) -> bool:
        """Vrai si la FSM est revenue en suivi nominal après un évitement."""
        return (
            self.final_state is AvoidState.NORMAL_TRACKING
            and AvoidState.WALL_FOLLOWING in self.states_seen
        )


def simulate(
    config: AvoidanceConfig,
    path: Sequence[Sequence[float]],
    *,
    steps: int = 600,
    dt: float = 0.1,
    world: VirtualWorld | None = None,
) -> SimResult:
    """Fait tourner la FSM contre un monde virtuel, sans matériel."""
    if steps <= 0:
        raise ValueError("steps doit être strictement positif")
    if dt <= 0.0:
        raise ValueError("dt doit être strictement positif")

    clock = _SimClock()
    avoider = LocalObstacleAvoider(config, clock=clock)
    drive = DifferentialDrive()
    scene = world or default_world()
    pose: Pose = (0.0, 0.0, 0.0)
    seen: list[AvoidState] = [avoider.state]
    output = None

    for _ in range(steps):
        reading = scene.read(pose)
        output = avoider.update(pose, reading, path)
        if output.state is not seen[-1]:
            seen.append(output.state)
        if output.state is AvoidState.FAIL_SAFE_STOP:
            break
        left = aseba_to_wheel_speed(
            output.left, max_unit=config.max_motor_unit,
            max_wheel_speed=drive.max_wheel_speed,
        )
        right = aseba_to_wheel_speed(
            output.right, max_unit=config.max_motor_unit,
            max_wheel_speed=drive.max_wheel_speed,
        )
        v, omega = drive.twist(left, right)
        pose = integrate_unicycle(pose, v, omega, dt)
        pose = (pose[0], pose[1], wrap_to_pi(pose[2]))
        clock.now += dt

    assert output is not None
    return SimResult(
        steps=steps,
        final_state=output.state,
        final_pose=pose,
        states_seen=tuple(seen),
        reason=output.reason,
    )


# ----------------------------------------------------------------------
# Affichage
# ----------------------------------------------------------------------
def _status_line(
    output: Any, reading: ProximityReading, pose: Pose
) -> str:
    prox = " ".join(f"{value:4.0f}" for value in reading.values)
    return (
        f"{output.state.value:<15} "
        f"prox=[{prox}] "
        f"mot=({output.left:+4d},{output.right:+4d}) "
        f"pose=({pose[0]:+.2f},{pose[1]:+.2f},{pose[2]:+.2f}) "
        f"{output.reason}"
    )


def _log_transition(previous: AvoidState | None, current: AvoidState, elapsed: float) -> None:
    if previous is None or current is not previous:
        print(f"\n[{elapsed:6.2f} s] {previous.value if previous else 'DEMARRAGE'} -> {current.value}")


# ----------------------------------------------------------------------
# Boucle robot
# ----------------------------------------------------------------------
async def run_robot(
    args: argparse.Namespace,
    config: AvoidanceConfig,
    path: Sequence[Sequence[float]],
) -> int:
    """Boucle temps réel sur le Thymio. Retourne un code de sortie."""
    from tdmclient import ClientAsync, aw

    client = ClientAsync()
    node = aw(client.wait_for_node(timeout=args.connect_timeout))
    if node is None:
        raise RuntimeError(
            f"aucun Thymio détecté en {args.connect_timeout:g} s "
            "(vérifier le câble USB et que le robot est allumé)"
        )
    aw(node.lock())
    print("Thymio verrouillé.")
    aw(
        node.wait_for_variables(
            {"motor.left.speed", "motor.right.speed", "prox.horizontal"}
        )
    )
    aw(node.watch(variables=True))
    print("Variables surveillées :", ", ".join(sorted(node.var)))

    avoider = LocalObstacleAvoider(config)
    drive = DifferentialDrive()
    pose: Pose = (0.0, 0.0, 0.0)
    period = 1.0 / args.rate
    start = time.monotonic()
    last = start
    previous_state: AvoidState | None = None
    code = 0

    try:
        while True:
            now = time.monotonic()
            dt = min(now - last, config.max_dt)
            last = now
            elapsed = now - start

            if args.duration > 0.0 and elapsed >= args.duration:
                print(f"\nDurée de {args.duration:.1f} s atteinte.")
                break

            reading = ProximityReading.from_payload(
                {"prox.horizontal": list(node.var["prox.horizontal"])}
            )
            output = avoider.update(pose, reading, path)

            if args.no_motors:
                targets = {"motor.left.target": [0], "motor.right.target": [0]}
            else:
                targets = output.motor_targets
            await node.set_variables(targets)

            left_meas = _scalar(node["motor.left.speed"])
            right_meas = _scalar(node["motor.right.speed"])
            left = aseba_to_wheel_speed(
                left_meas, max_unit=config.max_motor_unit,
                max_wheel_speed=drive.max_wheel_speed,
            )
            right = aseba_to_wheel_speed(
                right_meas, max_unit=config.max_motor_unit,
                max_wheel_speed=drive.max_wheel_speed,
            )
            v, omega = drive.twist(left, right)
            pose = integrate_unicycle(pose, v, omega, dt)
            pose = (pose[0], pose[1], wrap_to_pi(pose[2]))

            _log_transition(previous_state, output.state, elapsed)
            previous_state = output.state

            if args.verbose:
                print(_status_line(output, reading, pose))
            else:
                print(f"\r{_status_line(output, reading, pose)}", end="", flush=True)

            if output.state is AvoidState.FAIL_SAFE_STOP:
                print(f"\nArrêt de sécurité : {output.reason}")
                code = 1
                break

            await client.sleep(period)
    finally:
        print()
        try:
            await node.set_variables(
                {"motor.left.target": [0], "motor.right.target": [0]}
            )
        except Exception as exc:  # noqa: BLE001 - on ne veut jamais masquer l'arrêt
            print("Impossible d'arrêter les moteurs :", exc)
        try:
            await node.unlock()
        except Exception as exc:  # noqa: BLE001
            print("Impossible de unlock :", exc)

    return code


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_config(args: argparse.Namespace) -> AvoidanceConfig:
    """Construit la configuration en appliquant les surcharges de la CLI."""
    config = AvoidanceConfig(units=args.units)
    overrides = {
        "v_cruise": args.v_cruise,
        "v_pivot": args.v_pivot,
        "kp_side": args.kp_side,
        "target_prox_side": args.target_side,
        "threshold_front_collision": args.threshold_collision,
    }
    applied = {key: value for key, value in overrides.items() if value is not None}
    return replace(config, **applied) if applied else config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m mrproject.local_avoidance.run_avoidance",
        description="Test terrain de l'évitement local du Thymio II.",
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="tourner contre un mur virtuel, sans robot ni tdmclient",
    )
    parser.add_argument(
        "--duration", type=float, default=0.0,
        help="arrêt automatique après N secondes (0 = illimité)",
    )
    parser.add_argument(
        "--connect-timeout", type=float, default=10.0,
        help="délai d'attente du Thymio, en secondes (défaut : 10)",
    )
    parser.add_argument(
        "--rate", type=float, default=10.0,
        help="fréquence de la boucle, en Hz (défaut : 10)",
    )
    parser.add_argument(
        "--units", choices=("m", "mm"), default="m",
        help="unité de la pose et du chemin (défaut : m)",
    )
    parser.add_argument(
        "--path", type=Path, default=None,
        help="fichier de waypoints 'x,y' par ligne, en mètres",
    )
    parser.add_argument(
        "--path-length", type=float, default=3.0,
        help="longueur de la ligne droite synthétique, en mètres",
    )
    parser.add_argument(
        "--no-motors", action="store_true",
        help="calculer la FSM sans faire tourner les roues",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="une ligne de statut par cycle au lieu d'une ligne réécrite",
    )
    parser.add_argument(
        "--sim-steps", type=int, default=600,
        help="nombre de cycles simulés (défaut : 600)",
    )
    parser.add_argument("--v-cruise", type=int, default=None, help="vitesse de croisière")
    parser.add_argument("--v-pivot", type=int, default=None, help="vitesse de pivot")
    parser.add_argument("--kp-side", type=float, default=None, help="gain latéral")
    parser.add_argument("--target-side", type=int, default=None, help="consigne prox latérale")
    parser.add_argument(
        "--threshold-collision", type=int, default=None,
        help="seuil de collision frontale",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rate <= 0.0:
        print("--rate doit être strictement positif", file=sys.stderr)
        return 2

    try:
        config = build_config(args)
        path = load_path(args.path, length=args.path_length)
    except (ValueError, OSError) as exc:
        print(f"Configuration invalide : {exc}", file=sys.stderr)
        return 2

    print(f"Chemin nominal : {len(path)} waypoints, {path[0]} -> {path[-1]}")
    print(f"Unités : {config.units} | fréquence : {args.rate:g} Hz")

    if args.simulate:
        result = simulate(
            config, path, steps=args.sim_steps, dt=1.0 / args.rate
        )
        print("\nÉtats traversés :", " -> ".join(state.value for state in result.states_seen))
        print(
            f"Pose finale : ({result.final_pose[0]:+.2f}, {result.final_pose[1]:+.2f}, "
            f"{result.final_pose[2]:+.2f}) | motif : {result.reason}"
        )
        print("Réaccrochage réussi." if result.rejoined else "Réaccrochage non atteint.")
        return 0 if result.rejoined else 1

    code = 0
    try:
        code = asyncio.run(run_robot(args, config, path))
    except KeyboardInterrupt:
        print("\nInterruption clavier.")
        code = 130
    except Exception as exc:  # noqa: BLE001 - verrou, connexion, matériel
        name = type(exc).__name__
        if name == "NodeLockError":
            print("Verrou refusé : le robot est déjà utilisé par un autre client.")
        else:
            print(f"Erreur : {name}: {exc}")
        code = 2
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # tue le thread réseau de tdmclient, comme main.py


if __name__ == "__main__":
    raise SystemExit(main())
