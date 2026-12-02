# Évitement local d'obstacles

Couche réactive indépendante de la navigation globale. Quand un obstacle
imprévu bloque la trajectoire issue d'A*, la FSM contourne l'obstacle par la
gauche, longe son profil, puis réaccroche le chemin en aval du point de blocage
et rend la main au suivi nominal.

Aucun fichier existant n'est modifié : ce sous-paquet s'importe à côté de
`mrproject.thymio_control` et s'appelle depuis la boucle de `main.py`.

## Contenu

| Fichier | Rôle |
| --- | --- |
| `config.py` | `AvoidanceConfig` : tous les seuils, gains et vitesses |
| `sensors.py` | `ProximityReading` : nommage et validation de `prox.horizontal` |
| `avoider.py` | `LocalObstacleAvoider` : la FSM et `AvoidanceOutput` |
| `run_avoidance.py` | harnais exécutable : connexion Thymio, odométrie, mode simulation |

## Machine à états

```
NORMAL_TRACKING --collision frontale--> PIVOT_CLEAR
PIVOT_CLEAR     --avant dégagé + flanc droit vu--> WALL_FOLLOWING
WALL_FOLLOWING  --abscisse de dégagement franchie--> REJOIN_PATH
WALL_FOLLOWING  --coin convexe contourné et cap réaligné--> REJOIN_PATH
REJOIN_PATH     --position et cap dans les tolérances--> NORMAL_TRACKING
PIVOT_CLEAR / WALL_FOLLOWING / REJOIN_PATH --garde-fou--> FAIL_SAFE_STOP
```

`FAIL_SAFE_STOP` est verrouillé : seul `reset()` en sort.

## Interface

```python
out = avoider.update(pose, sensor_data, global_path)
```

* `pose` : `(x, y, theta)` du filtre de Kalman, en millimètres par défaut
  (`AvoidanceConfig(units="m")` pour des mètres).
* `sensor_data` : `{"prox.horizontal": [...]}` (forme de `node.var`), une
  séquence de 7 entiers, ou un `ProximityReading`.
* `global_path` : liste de waypoints `(x, y)` dans la même unité que la pose, ou
  une `Trajectory` déjà en mètres.

Retour : `AvoidanceOutput` avec `left`, `right` (unités Aseba), `state`, `v`,
`omega`, `s_hit`, `s_rejoin`, `rejoin_point`, `reason`, plus les raccourcis
`motor_speeds` et `motor_targets`.

## Test terrain

`run_avoidance.py` est un « main » autonome : pas de caméra, pas d'A*, pas de
Kalman. La pose est reconstruite par odométrie à partir des vitesses de roues
mesurées, et le chemin nominal est une ligne droite synthétique (ou un fichier
de waypoints).

```bash
# sur le robot
python -m mrproject.local_avoidance.run_avoidance

# sans robot, contre un mur virtuel
python -m mrproject.local_avoidance.run_avoidance --simulate

# observation sans faire tourner les roues
python -m mrproject.local_avoidance.run_avoidance --no-motors --verbose

# chemin explicite et arrêt automatique
python -m mrproject.local_avoidance.run_avoidance --path waypoints.txt --duration 30
```

Options utiles : `--rate` (Hz), `--units {m,mm}`, `--path-length`,
`--connect-timeout`, `--sim-steps`, et les surcharges `--v-cruise`, `--v-pivot`,
`--kp-side`, `--target-side`, `--threshold-collision`.

Le script verrouille le nœud, surveille `prox.horizontal` et les vitesses de
roues, envoie `motor.left.target` / `motor.right.target` à chaque cycle, puis
arrête les moteurs et libère le verrou dans tous les cas (Ctrl+C, timeout,
`FAIL_SAFE_STOP`, erreur de connexion). Code de sortie : `0` succès, `1` arrêt
de sécurité, `2` configuration ou connexion invalide, `130` interruption.

## Raccordement dans `main.py`

À placer dans l'état `MOVE`, à la place du `# TODO : suivre le chemin` :

```python
from mrproject.local_avoidance import LocalObstacleAvoider

avoider = LocalObstacleAvoider()          # une seule fois, avant la boucle

# dans la branche "MOVE", après localization.update_estim(...)
prox = list(node.var["prox.horizontal"])
out = avoider.update(pos_est, {"prox.horizontal": prox}, path)

await node.set_variables(out.motor_targets)

if out.state is AvoidState.FAIL_SAFE_STOP:
    print("évitement local :", out.reason)
    state = "ERROR"
```

`node.watch(variables=True)` est déjà appelé dans `main.py`, donc
`node.var["prox.horizontal"]` est à jour sans requête supplémentaire. Ajouter
`await node.wait_for_variables({"prox.horizontal"})` à l'initialisation.

## Points d'attention

* **Unités** : le Kalman travaille en millimètres, `thymio_control` en mètres.
  Le module convertit à la frontière ; ne pas lui passer un chemin en mètres
  avec `units="mm"`.
* **Chemin** : `navigation.nav` bloque sur `plt.show()` et lève une
  `TypeError` si A* échoue. Appeler `nav` hors de la boucle temps réel, et
  passer `None` au module en cas d'échec : il se verrouille proprement en
  `FAIL_SAFE_STOP` au lieu de planter.
* **Fréquence** : le module mesure son propre `dt` (`time.monotonic`) et le
  borne à `max_dt`. Il ne bloque jamais et ne fait aucune I/O.
* **Réglage** : `target_prox_side` et `threshold_*` sont en valeurs brutes de
  capteur, à recalibrer sur le sol et l'éclairage réels.
* **Lissage** : `prox_smoothing` fait décroître les mesures vers zéro sans les
  atteindre. Les tests d'absence de bord comparent donc au seuil
  `threshold_side_detect`, jamais à `0`.

## Vérification

```bash
python tests/test_local_avoidance.py
python tests/test_run_avoidance.py
```

37 scénarios hors matériel : chaque transition, les garde-fous, la saturation
moteur, les deux systèmes d'unités, la validation des entrées, les conversions
Aseba, le chargement de chemin et une simulation complète qui réaccroche.
