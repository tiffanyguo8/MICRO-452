from mrproject import kalman
from mrproject import vision
# import kalman
# import vision
import numpy as np

THRESHOLD = 5 # 5cm

def update_estim(frame, pos_est, P, l_motor_speed, r_motor_speed, pos_meas=None, dt=0.1):
    """
    Update robot state estimation using vision and odometry
    """
    print('pos_meas ', pos_meas)
    # x_old, y_old, heading_old = old_cam_meas
    # print('', x_old, y_old)

    # if np.linalg.norm(np.array([x_meas, y_meas]) - np.array([x_old, y_old])) > THRESHOLD:
    #     print('kidnapping')
    #     return 
    # if [x_meas, y_meas]==[x_old, y_old]:
    #     pos_meas = None
    # else: 
    #     pos_meas = np.array([x_meas, y_meas, heading_meas])

    # elif measurement:
    #     pos_meas = np.array([x_meas, y_meas, heading_meas])
    # else: 
    #     pos_meas = None


    # update Kalman filter
    pos_est, P = kalman.kalman(
        pos_est, 
        l_motor_speed, 
        r_motor_speed, 
        P, 
        dt=dt, 
        pos_meas=pos_meas
    )
    return pos_est, P