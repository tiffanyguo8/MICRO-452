"""Évitement local d'obstacles pour le Thymio II.

Ce sous-paquet ajoute une couche réactive indépendante de la navigation
globale : quand un obstacle imprévu bloque la trajectoire issue d'A*, une
machine à états contourne l'obstacle puis réaccroche le chemin nominal.

Le reste du projet n'est pas modifié : le module s'importe à côté de
:mod:`mrproject.thymio_control` et s'appelle depuis la boucle existante.

Exemple minimal
---------------
>>> from mrproject.local_avoidance import LocalObstacleAvoider
>>> avoider = LocalObstacleAvoider()
>>> out = avoider.update(pose_mm, {"prox.horizontal": prox}, path_mm)
>>> out.state
<AvoidState.NORMAL_TRACKING: 'NORMAL_TRACKING'>
>>> out.motor_targets
{'motor.left.target': [220], 'motor.right.target': [220]}
"""

from __future__ import annotations

from .avoider import AvoidanceOutput, AvoidState, LocalObstacleAvoider
from .config import AvoidanceConfig
from .sensors import ProximityReading

__all__ = [
    "AvoidanceConfig",
    "AvoidanceOutput",
    "AvoidState",
    "LocalObstacleAvoider",
    "ProximityReading",
]

__version__ = "0.1.0"
