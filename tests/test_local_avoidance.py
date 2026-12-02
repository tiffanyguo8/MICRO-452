"""Vérification hors matériel de la FSM d'évitement local.

Aucune dépendance à pytest : le fichier s'exécute directement

    python tests/test_local_avoidance.py

et reste compatible avec ``pytest tests/`` si le groupe l'ajoute plus tard.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrproject.local_avoidance import (  # noqa: E402
    AvoidanceConfig,
    AvoidState,
    LocalObstacleAvoider,
    ProximityReading,
)
from mrproject.thymio_control import Trajectory  # noqa: E402

PATH_M = [(0.0, 0.0), (2.0, 0.0)]
PATH_MM = [(0.0, 0.0), (2000.0, 0.0)]
FREE = [0, 0, 0, 0, 0, 0, 0]


class FakeClock:
    """Horloge monotone contrôlée par le test."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def make_avoider(**overrides) -> tuple[LocalObstacleAvoider, FakeClock]:
    params: dict = {"units": "m", "prox_smoothing": 1.0}
    params.update(overrides)
    clock = FakeClock()
    return LocalObstacleAvoider(AvoidanceConfig(**params), clock=clock), clock


def prox(*values: int) -> dict[str, list[int]]:
    return {"prox.horizontal": list(values)}


# ----------------------------------------------------------------------
# État 0 : suivi nominal
# ----------------------------------------------------------------------
def test_normal_tracking_avance() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.NORMAL_TRACKING, out.state
    assert out.left > 0 and out.right > 0, out.motor_speeds
    assert out.reason == "suivi_nominal"


def test_normal_tracking_accepte_une_trajectoire() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(*FREE), Trajectory(PATH_M))
    assert out.state is AvoidState.NORMAL_TRACKING
    assert out.left > 0


def test_arrivee_arrete_les_moteurs() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((2.0, 0.0, 0.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.NORMAL_TRACKING
    assert out.stopped, out.motor_speeds
    assert out.reason == "arrive"


# ----------------------------------------------------------------------
# État 1 : dégagement frontal
# ----------------------------------------------------------------------
def test_collision_frontale_entre_en_pivot() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    assert out.state is AvoidState.PIVOT_CLEAR, out.state
    assert out.stopped, out.motor_speeds
    assert out.s_hit == 0.0, out.s_hit
    assert out.s_rejoin == 0.25, out.s_rejoin
    assert out.rejoin_point == (0.25, 0.0), out.rejoin_point


def test_pivot_pivote_a_gauche() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    assert out.state is AvoidState.PIVOT_CLEAR
    assert out.left < 0 < out.right, out.motor_speeds


def test_pivot_vers_suivi_contour() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING, out.state
    assert out.reason == "suivi_contour"


def test_pivot_timeout_verrouille() -> None:
    avoider, clock = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = None
    for _ in range(30):
        clock.advance(0.2)
        out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
        if out.state is AvoidState.FAIL_SAFE_STOP:
            break
    assert out is not None and out.state is AvoidState.FAIL_SAFE_STOP, out.state
    assert out.stopped
    assert out.reason == "timeout_pivot"


# ----------------------------------------------------------------------
# État 2 : suivi de contour
# ----------------------------------------------------------------------
def test_regulateur_eloigne_quand_trop_proche() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 3000, 0, 0), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING
    assert out.left < out.right, out.motor_speeds


def test_regulateur_resserre_quand_trop_loin() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1000, 0, 0), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING
    assert out.left > out.right, out.motor_speeds


def test_obstacle_frontal_repivote() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 2000, 0, 1500, 0, 0), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING
    assert out.reason == "pivot_prioritaire"
    assert out.motor_speeds == (-180, 180), out.motor_speeds


def test_perte_de_bord_vire_a_droite() -> None:
    avoider, clock = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = None
    for step in range(1, 5):
        clock.advance(0.1)
        out = avoider.update((0.0, 0.1 * step, 1.2), prox(*FREE), PATH_M)
    assert out is not None and out.state is AvoidState.WALL_FOLLOWING
    assert out.reason == "coin_convexe_virage_droite", out.reason
    assert out.left > out.right, out.motor_speeds


def test_bord_perdu_tout_droit() -> None:
    avoider, clock = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    clock.advance(0.1)
    out = avoider.update((0.0, 0.05, 1.2), prox(*FREE), PATH_M)
    assert out.state is AvoidState.WALL_FOLLOWING
    assert out.reason == "bord_perdu", out.reason
    assert out.left == out.right, out.motor_speeds


def test_coin_contourne_rejoint() -> None:
    avoider, clock = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = None
    for step in range(1, 5):
        clock.advance(0.1)
        out = avoider.update((0.0, 0.1 * step, 0.1), prox(*FREE), PATH_M)
    assert out is not None and out.state is AvoidState.REJOIN_PATH, out.state


def test_boucle_fermee_verrouille() -> None:
    avoider, clock = make_avoider()
    path = [(0.0, 0.0), (10.0, 0.0)]
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), path)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), path)
    out = None
    for step in range(1, 10):
        clock.advance(0.1)
        out = avoider.update((0.0, 0.5 * step, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), path)
        if out.state is AvoidState.FAIL_SAFE_STOP:
            break
    assert out is not None and out.state is AvoidState.FAIL_SAFE_STOP, out.state
    assert out.reason == "distance_contour_depassee", out.reason


# ----------------------------------------------------------------------
# État 3 : réaccrochage
# ----------------------------------------------------------------------
def test_depassement_abscisse_declenche_retour() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = avoider.update((0.5, 0.3, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    assert out.state is AvoidState.REJOIN_PATH, out.state
    assert out.reason == "retour_chemin"


def test_retour_se_termine_sur_le_chemin() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    avoider.update((0.5, 0.3, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = avoider.update((0.25, 0.0, 0.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.NORMAL_TRACKING, out.state
    assert out.left > 0 and out.right > 0, out.motor_speeds
    assert out.s_hit is None and out.s_rejoin is None


def test_retour_avec_ecart_de_cap_reste_en_retour() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    avoider.update((0.5, 0.3, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = avoider.update((0.25, 0.0, math.pi / 2.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.REJOIN_PATH, out.state


def test_nouvel_obstacle_pendant_retour_repivote() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    avoider.update((0.5, 0.3, 0.0), prox(0, 0, 0, 0, 1500, 0, 0), PATH_M)
    out = avoider.update((0.5, 0.3, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    assert out.state is AvoidState.PIVOT_CLEAR, out.state
    assert out.reason == "collision_pendant_retour"


# ----------------------------------------------------------------------
# État 4 : sécurité et robustesse des entrées
# ----------------------------------------------------------------------
def test_verrouillage_persistant() -> None:
    avoider, clock = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    for _ in range(30):
        clock.advance(0.2)
        avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.FAIL_SAFE_STOP
    assert out.stopped
    avoider.reset()
    assert avoider.state is AvoidState.NORMAL_TRACKING


def test_capteurs_invalides_verrouillent() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0), PATH_M)
    assert out.state is AvoidState.FAIL_SAFE_STOP
    assert out.reason.startswith("capteurs_invalides")


def test_pose_invalide_verrouille() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, float("nan"), 0.0), prox(*FREE), PATH_M)
    assert out.state is AvoidState.FAIL_SAFE_STOP
    assert out.reason.startswith("pose_invalide")


def test_chemin_absent_verrouille() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(*FREE), None)
    assert out.state is AvoidState.FAIL_SAFE_STOP
    assert out.reason.startswith("chemin_invalide")


def test_payloads_equivalents() -> None:
    reading = ProximityReading.from_payload([0, 100, 200, 300, 400, 500, 600])
    assert reading.front_center == 200
    assert reading.side_right == 400
    assert reading.rear_left == 600
    assert reading.front_max == 300
    assert ProximityReading.from_payload({"prox_horizontal": [1] * 7}).side_right == 1
    assert ProximityReading.from_payload(reading) is reading
    short = ProximityReading.from_payload([0, 0, 0, 0, 0])
    assert short.rear_left == 0.0


def test_lissage_exponentiel() -> None:
    avoider, _ = make_avoider(prox_smoothing=0.5)
    avoider.update((0.0, 0.0, 0.0), prox(*FREE), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 1000, 0, 0, 0, 0), PATH_M)
    assert out.state is AvoidState.NORMAL_TRACKING


def test_unites_millimetres() -> None:
    config = AvoidanceConfig(units="mm", prox_smoothing=1.0)
    avoider = LocalObstacleAvoider(config, clock=FakeClock())
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_MM)
    assert out.state is AvoidState.PIVOT_CLEAR
    assert out.s_rejoin == 0.25, out.s_rejoin
    assert out.rejoin_point == (0.25, 0.0), out.rejoin_point


def test_format_des_consignes_moteur() -> None:
    avoider, _ = make_avoider()
    out = avoider.update((0.0, 0.0, 0.0), prox(*FREE), PATH_M)
    targets = out.motor_targets
    assert set(targets) == {"motor.left.target", "motor.right.target"}
    assert all(isinstance(value, list) and len(value) == 1 for value in targets.values())
    assert all(-500 <= value[0] <= 500 for value in targets.values())


def test_saturation_moteur() -> None:
    avoider, _ = make_avoider()
    avoider.update((0.0, 0.0, 0.0), prox(0, 0, 3000, 0, 0, 0, 0), PATH_M)
    out = avoider.update((0.0, 0.0, 0.0), prox(0, 0, 0, 0, 4500, 0, 0), PATH_M)
    assert -500 <= out.left <= 500 and -500 <= out.right <= 500, out.motor_speeds


def main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    failures = 0
    for name, test in tests:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"ECHEC  {name}: {exc}")
        else:
            print(f"OK     {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passes")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
