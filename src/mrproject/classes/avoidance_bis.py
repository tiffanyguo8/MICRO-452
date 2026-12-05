import numpy as np

TSHD = 100
VAL_MAX = 3500
K_TURN = 0.07       # était 0.12
FRONT_SLOW = 0.5    # était 0.7
V_MIN = 0.08        # vitesse d'avance minimale pendant l'évitement (m/s)
MAX_DIFF = 0.08     # écart max ajouté entre les roues (m/s)
W = np.array([0.15, 1.0, 0.0, -1.0, -0.15])   # capteurs extérieurs presque ignorés

def sensors_val(node):
    val = list(node["prox.horizontal"])[:5]
    keys = ['leftleft', 'leftmid', 'mid', 'rightmid', 'rightright']
    return dict(zip(keys, val)), any(v > TSHD for v in val)

def avoid_obstacle(sensors, vl, vr):
    raw = np.array(list(sensors.values()), dtype=float)
    s = np.clip((raw - TSHD) / (VAL_MAX - TSHD), 0, 1)
    s = np.sqrt(s)

    R = float(W @ s)
    if s[2] > 0.2 and abs(R) < 0.15:
        R = 0.6 * s[2]

    front = max(s[1], s[2], s[3])
    v = 0.5 * (vl + vr) * (1.0 - FRONT_SLOW * front)
    if s[2] < 0.8:                      # pivot seulement si l'obstacle est collé devant
        v = max(v, V_MIN)

    diff = np.clip(K_TURN * R, -MAX_DIFF, MAX_DIFF)
    omega_ctrl = 0.5 * (vr - vl)        # garde la part de virage du pure pursuit
    print("s:", np.round(s, 2), "R:", round(R, 2))
    return v - omega_ctrl + diff, v + omega_ctrl - diff