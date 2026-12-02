"""Vérification hors matériel du harnais ``run_avoidance``.

    python tests/test_run_avoidance.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrproject.local_avoidance import AvoidanceConfig, AvoidState  # noqa: E402
from mrproject.local_avoidance.run_avoidance import (  # noqa: E402
    aseba_to_wheel_speed,
    build_config,
    default_world,
    load_path,
    parse_args,
    ray_segment_distance,
    simulate,
)
from mrproject.thymio_control import DifferentialDrive  # noqa: E402

PATH_M = [(0.0, 0.0), (3.0, 0.0)]


def test_conversion_aseba_aller_retour() -> None:
    drive = DifferentialDrive()
    for unit in (-500, -180, 0, 220, 500):
        speed = aseba_to_wheel_speed(
            unit, max_unit=500, max_wheel_speed=drive.max_wheel_speed
        )
        assert drive.aseba_speed(speed) == unit, (unit, speed)


def test_conversion_aseba_sature() -> None:
    assert aseba_to_wheel_speed(900, max_unit=500, max_wheel_speed=0.2) == 0.2
    assert aseba_to_wheel_speed(-900, max_unit=500, max_wheel_speed=0.2) == -0.2


def test_rayon_segment() -> None:
    wall = ((1.0, -1.0), (1.0, 1.0))
    assert ray_segment_distance((0.0, 0.0), 0.0, wall) == 1.0
    assert math.isinf(ray_segment_distance((0.0, 0.0), math.pi, wall))
    assert math.isinf(ray_segment_distance((0.0, 2.0), 0.0, wall))


def test_monde_virtuel_detecte_le_mur() -> None:
    world = default_world()
    reading = world.read((0.95, 0.0, 0.0))
    assert reading.front_center > 0, reading
    assert reading.front_max > 0
    assert world.read((0.0, 0.0, 0.0)).front_max == 0


def test_chargement_chemin_synthetique() -> None:
    assert load_path(None, length=2.5) == [(0.0, 0.0), (2.5, 0.0)]


def test_chargement_chemin_fichier() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "waypoints.txt"
        path.write_text(
            "# commentaire\n0,0\n\n1.5, 0.5\n2;1\n", encoding="utf-8"
        )
        assert load_path(path, length=1.0) == [(0.0, 0.0), (1.5, 0.5), (2.0, 1.0)]


def test_chargement_chemin_invalide() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.txt"
        path.write_text("0,0\n", encoding="utf-8")
        try:
            load_path(path, length=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("un seul waypoint aurait dû être refusé")


def test_surcharges_cli() -> None:
    args = parse_args(["--v-cruise", "150", "--kp-side", "0.05"])
    config = build_config(args)
    assert config.v_cruise == 150
    assert config.kp_side == 0.05
    assert config.v_pivot == AvoidanceConfig().v_pivot


def test_simulation_rejoint_le_chemin() -> None:
    result = simulate(AvoidanceConfig(units="m"), PATH_M, steps=500)
    assert result.rejoined, (result.final_state, result.states_seen)
    assert result.states_seen[0] is AvoidState.NORMAL_TRACKING
    assert AvoidState.WALL_FOLLOWING in result.states_seen
    assert AvoidState.REJOIN_PATH in result.states_seen
    assert abs(result.final_pose[1]) < 0.05, result.final_pose


def test_simulation_sans_obstacle() -> None:
    from mrproject.local_avoidance.run_avoidance import VirtualWorld

    result = simulate(
        AvoidanceConfig(units="m"), PATH_M, steps=100, world=VirtualWorld(())
    )
    assert result.states_seen == (AvoidState.NORMAL_TRACKING,), result.states_seen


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
