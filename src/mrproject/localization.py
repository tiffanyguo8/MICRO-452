from mrproject import kalman
from mrproject import vision
import numpy as np

THRESHOLD = 5 # 5cm

def update_estim(frame, pos_est, P, l_motor_speed, r_motor_speed, old_cam_meas, dt=0.1):
    """
    Update robot state estimation using vision and odometry
    """
    x_old, y_old, heading_old = old_cam_meas
    x_meas, y_meas, heading_meas = vision.detect_aruco(frame)

    if np.linalg.norm(np.array([x_meas, y_meas]) - np.array([x_old, y_old])) > THRESHOLD:
        print('kidnapping')
        return 
    elif [x_meas, y_meas]==[x_old, y_old]:
        x_measured = None
    else: 
        x_measured = np.array([x_meas, y_meas, heading_meas])

    # elif measurement:
    #     x_measured = np.array([x_meas, y_meas, heading_meas])
    # else: 
    #     x_measured = None


    # update Kalman filter
    pos_est, P = kalman.kalman(
        pos_est, 
        l_motor_speed, 
        r_motor_speed, 
        P, 
        dt=dt, 
        x_measured=x_measured
    )
    return pos_est, P