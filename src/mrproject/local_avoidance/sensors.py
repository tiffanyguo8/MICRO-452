"""Lecture normalisée des capteurs de proximité du Thymio II.

Le firmware expose ``prox.horizontal`` comme un tableau de sept entiers, dans
l'ordre suivant (vue de dessus, robot face à l'observateur) :

===== ==========================================
Index Position
===== ==========================================
0     avant gauche, extérieur
1     avant gauche
2     plein centre
3     avant droit
4     avant droit, extérieur (flanc droit)
5     arrière droit
6     arrière gauche
===== ==========================================

Les valeurs vont de ``0`` (rien devant) à environ ``4500`` (contact). Ce module
ne fait que nommer et valider ces indices : il ne dépend ni de ``tdmclient`` ni
du matériel, ce qui le rend testable hors robot.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SENSOR_COUNT = 7
"""Nombre de capteurs horizontaux exposés par le Thymio II."""

MIN_SENSOR_COUNT = 5
"""Nombre minimal accepté : les capteurs arrière sont optionnels."""

PAYLOAD_KEYS = ("prox.horizontal", "prox_horizontal")
"""Clés reconnues dans un dictionnaire de mesures."""


def _as_float_tuple(values: Any) -> tuple[float, ...]:
    """Convertit un tableau (liste, ``numpy.ndarray``, ``ArrayCache``) en tuple."""
    if isinstance(values, (str, bytes)):
        raise ValueError("les mesures doivent être une séquence numérique")
    try:
        raw = list(values)
    except TypeError as exc:
        raise ValueError(
            f"mesures non itérables de type {type(values).__name__}"
        ) from exc
    out: list[float] = []
    for value in raw:
        try:
            out.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"mesure non numérique : {value!r}") from exc
    return tuple(out)


@dataclass(frozen=True)
class ProximityReading:
    """Mesures de proximité nommées, dans l'ordre du firmware.

    Parameters
    ----------
    values:
        Séquence de 5 à 7 valeurs. Les indices absents (capteurs arrière) sont
        traités comme nuls.
    """

    values: tuple[float, ...]
    """Valeurs brutes, indexées comme ``prox.horizontal``."""

    def __post_init__(self) -> None:
        if not MIN_SENSOR_COUNT <= len(self.values) <= SENSOR_COUNT:
            raise ValueError(
                f"attendu entre {MIN_SENSOR_COUNT} et {SENSOR_COUNT} mesures, "
                f"reçu {len(self.values)}"
            )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_payload(cls, payload: Any) -> "ProximityReading":
        """Construit une mesure depuis un dictionnaire, une séquence ou l'objet.

        Accepte ``{"prox.horizontal": [...]}`` (forme de ``node.var``), une
        liste de 7 entiers, ou une instance déjà construite.
        """
        if isinstance(payload, cls):
            return payload
        if isinstance(payload, Mapping):
            for key in PAYLOAD_KEYS:
                if key in payload:
                    return cls(_as_float_tuple(payload[key]))
            raise ValueError(
                f"clé absente : attendu l'une de {PAYLOAD_KEYS}, "
                f"reçu {sorted(map(str, payload))}"
            )
        if isinstance(payload, Sequence) or hasattr(payload, "__len__"):
            return cls(_as_float_tuple(payload))
        raise ValueError(
            f"mesures non exploitables de type {type(payload).__name__}"
        )

    # ------------------------------------------------------------------
    # Accès nommés
    # ------------------------------------------------------------------
    def _at(self, index: int) -> float:
        return self.values[index] if index < len(self.values) else 0.0

    @property
    def front_left_outer(self) -> float:
        """``prox.horizontal[0]`` : avant gauche extérieur."""
        return self._at(0)

    @property
    def front_left(self) -> float:
        """``prox.horizontal[1]`` : avant gauche."""
        return self._at(1)

    @property
    def front_center(self) -> float:
        """``prox.horizontal[2]`` : plein centre."""
        return self._at(2)

    @property
    def front_right(self) -> float:
        """``prox.horizontal[3]`` : avant droit."""
        return self._at(3)

    @property
    def side_right(self) -> float:
        """``prox.horizontal[4]`` : flanc droit, capteur de suivi de contour."""
        return self._at(4)

    @property
    def rear_right(self) -> float:
        """``prox.horizontal[5]`` : arrière droit (0 si absent)."""
        return self._at(5)

    @property
    def rear_left(self) -> float:
        """``prox.horizontal[6]`` : arrière gauche (0 si absent)."""
        return self._at(6)

    @property
    def front_max(self) -> float:
        """Maximum des trois capteurs frontaux centraux ``[1]``, ``[2]``, ``[3]``."""
        return max(self.front_left, self.front_center, self.front_right)

    def smoothed(self, previous: "ProximityReading | None", alpha: float) -> "ProximityReading":
        """Filtre exponentiel : ``alpha * mesure + (1 - alpha) * précédent``.

        Lisse le bruit des capteurs infrarouges sans introduire de latence
        supérieure à un cycle de la boucle de contrôle.
        """
        if previous is None or alpha >= 1.0:
            return self
        if alpha <= 0.0:
            return previous
        count = max(len(self.values), len(previous.values))
        merged = tuple(
            alpha * self._at(i) + (1.0 - alpha) * previous._at(i)
            for i in range(count)
        )
        return ProximityReading(merged)

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __repr__(self) -> str:
        joined = ", ".join(f"{value:.0f}" for value in self.values)
        return f"ProximityReading([{joined}])"
