import kalman
import numpy as np

THRESHOLD = 5 # 5cm

def update_estim(pos_est, P, l_motor_speed, r_motor_speed, pos_meas=None, dt=0.1):
    """
    Update robot state estimation using vision and odometry
    """

    pos_est, P = kalman.kalman(
        pos_est, 
        l_motor_speed, 
        r_motor_speed, 
        P, 
        dt=dt, 
        pos_meas=pos_meas
    )
    return pos_est, P