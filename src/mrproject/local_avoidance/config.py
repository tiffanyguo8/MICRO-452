"""Réglages de l'évitement local d'obstacles.

Toutes les constantes du contrôleur réactif sont regroupées ici, dans un objet
immuable, afin qu'un réglage sur le robot ne demande jamais d'éditer la logique
de la machine à états.

Deux familles d'unités cohabitent volontairement :

* les **seuils capteurs** et les **vitesses moteur** sont en unités brutes
  (``prox.horizontal`` dans ``[0, ~4500]``, ``motor.*.target`` dans
  ``[-500, 500]``), parce que c'est ce que le firmware Thymio échange ;
* les **distances et tolérances géométriques** sont en mètres, comme dans
  :mod:`mrproject.thymio_control`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class AvoidanceConfig:
    """Constantes de la FSM d'évitement local."""

    # ------------------------------------------------------------------
    # Seuils capteurs (valeurs brutes de ``prox.horizontal``)
    # ------------------------------------------------------------------
    threshold_front_collision: int = 2500
    """Obstacle franc devant : déclenche l'arrêt et l'entrée en évitement."""

    threshold_front_clear: int = 1000
    """Sous ce seuil, l'avant est considéré comme dégagé."""

    threshold_front_obstacle: int = 1800
    """Pendant le suivi de contour, seuil au-delà duquel on repivote."""

    threshold_side_detect: int = 800
    """Détection de l'obstacle sur le flanc droit (capteur ``[4]``)."""

    target_prox_side: int = 2000
    """Consigne de distance latérale : valeur visée sur ``prox.horizontal[4]``."""

    prox_smoothing: float = 0.6
    """Gain du filtre exponentiel sur les capteurs (1.0 = aucun lissage)."""

    # ------------------------------------------------------------------
    # Vitesses de consigne (unités Aseba, ``[-500, 500]``)
    # ------------------------------------------------------------------
    v_cruise: int = 220
    """Vitesse de croisière pendant le suivi de contour."""

    v_pivot: int = 180
    """Vitesse de rotation sur place (roues en sens opposés)."""

    v_rejoin: int = 200
    """Vitesse de croisière pendant le retour vers le chemin."""

    v_edge_turn: int = 120
    """Borne du virage à droite quand le bord est perdu (coin convexe)."""

    # ------------------------------------------------------------------
    # Gains d'asservissement
    # ------------------------------------------------------------------
    kp_side: float = 0.08
    """Gain proportionnel du régulateur latéral (unités Aseba par unité prox)."""

    kp_edge: float = 80.0
    """Gain du virage de contournement de coin, en unités Aseba par radian."""

    edge_align_tolerance: float = 0.35
    """Écart de cap sous lequel le coin est considéré contourné, en radians."""

    kp_heading: float = 2.0
    """Gain proportionnel de l'asservissement de cap, en 1/s."""

    # ------------------------------------------------------------------
    # Géométrie du réaccrochage (mètres)
    # ------------------------------------------------------------------
    d_safe: float = 0.25
    """Distance curviligne minimale entre le point de blocage et le retour."""

    epsilon_dist: float = 0.06
    """Tolérance de position sur le point de réaccrochage."""

    epsilon_theta: float = 0.25
    """Tolérance de cap sur la tangente du chemin, en radians."""

    rejoin_search_back: float = 0.20
    """Fenêtre de projection arrière pendant le suivi de contour."""

    rejoin_search_ahead: float = 2.00
    """Fenêtre de projection avant pendant le suivi de contour."""

    # ------------------------------------------------------------------
    # Garde-fous
    # ------------------------------------------------------------------
    max_pivot_angle: float = 2.0 * math.pi
    """Rotation cumulée au-delà de laquelle le robot est considéré encerclé."""

    edge_loss_distance: float = 0.15
    """Distance parcourue sans voir le flanc avant de contourner le coin."""

    max_follow_distance: float = 3.00
    """Distance cumulée maximale en suivi de contour, en mètres."""

    max_follow_rotation: float = 2.0 * math.pi
    """Rotation cumulée maximale en suivi de contour, en radians."""

    timeout_pivot: float = 4.0
    """Durée maximale du dégagement initial, en secondes."""

    timeout_follow: float = 30.0
    """Durée maximale du suivi de contour, en secondes."""

    timeout_rejoin: float = 15.0
    """Durée maximale du retour vers le chemin, en secondes."""

    max_dt: float = 0.5
    """Pas de temps maximal accepté entre deux appels, en secondes."""

    # ------------------------------------------------------------------
    # Entrées / sorties
    # ------------------------------------------------------------------
    units: Literal["mm", "m"] = "mm"
    """Unité de la pose et du chemin fournis à :meth:`update`."""

    max_motor_unit: int = 500
    """Saturation matérielle des consignes moteur."""

    def __post_init__(self) -> None:
        if self.units not in ("mm", "m"):
            raise ValueError(f"units doit valoir 'mm' ou 'm', reçu {self.units!r}")
        if not 0.0 < self.prox_smoothing <= 1.0:
            raise ValueError("prox_smoothing doit appartenir à ]0, 1]")
        if self.d_safe <= 0.0:
            raise ValueError("d_safe doit être strictement positif")
        if self.max_motor_unit <= 0:
            raise ValueError("max_motor_unit doit être strictement positif")
        for name in ("v_cruise", "v_pivot", "v_rejoin", "v_edge_turn"):
            value = getattr(self, name)
            if value < 0 or value > self.max_motor_unit:
                raise ValueError(
                    f"{name} doit appartenir à [0, {self.max_motor_unit}], reçu {value}"
                )
