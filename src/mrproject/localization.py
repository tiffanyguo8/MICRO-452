from mrproject import kalman
from mrproject import vision

def update_estim(frame, pos_est, P, dt=0.1):
    """
    Update robot state estimation using vision and odometry
    """
    x_mes, y_mes, heading_mes = vision.detect_aruco(frame)

    # get motor speeds from sensors
    #l_speed, r_speed = get_motors_speed()  

    # update Kalman filter
    pos_est, P = kalman(
        pos_est, 
        # l_speed, 
        # r_speed, 
        P, 
        dt=dt, 
        x_measured=(x_mes, y_mes, heading_mes)
    )
    return pos_est, P