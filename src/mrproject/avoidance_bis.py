import numpy as np

TSHD = 0#1000 # around 7-8 cm
VAL_MAX = 4500
K = 120

def sensors_val(node):
    val = list(node["prox.horizontal"])
    sensors = {'leftleft' : val[0], 
               'leftmid' : val[1],
                'mid' : val[2],
                'rightmid' : val[3],
                'rightright' : val[4]
                }
    # ordered_sensors = dict(sorted(sensors.items(), key=lambda item: item[1]))
    # return ordered_sensors, sum(sensors.values > TSHD) > 0
    return sensors, sum(np.array(list(sensors.values())) > TSHD) > 0

def avoid_obstacle(sensors, l_speed, r_speed):
    s = np.clip((np.array(list(sensors.values())) - TSHD) / (VAL_MAX - TSHD), 0, 1)
    R = s[0] + 0.5*s[1] - 0.5*s[3] - s[4]

    # Réduction de la vitesse si obstacle frontal
    front = s[2]
    left_speed = l_speed * (1 - 0.8 * front)
    right_speed = r_speed * (1 - 0.8 * front)

    # Calcul des vitesses
    left_speed = left_speed + K * R
    right_speed = right_speed - K * R

    # Limitation des vitesses
    # left_speed = np.clip(left_speed, -200, 200)
    # right_speed = np.clip(right_speed, -200, 200)

    return left_speed, right_speed