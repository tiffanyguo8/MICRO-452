import numpy as np
import cv2
from matplotlib import pyplot as plt
import time
from mrproject import vision
from mrproject import navigation
from mrproject import kalman
from mrproject import localization
from tdmclient import ClientAsync
from tdmclient.clientasync import NodeLockError
import os, sys


# def test() -> None:
#     # vision.video_hough_circles()
#     # vision.video_detect_aruco()

#     # image = cv2.imread("/Users/tiffyg/Downloads/IMG_2404.png")
#     image = cv2.imread("/Users/tiffyg/Downloads/IMG_2432.png")
#     image = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_AREA)
#     print(vision.get_occupancy_grid(image, 1))

# def state_machine() -> None:
#     state = "INIT"
#     resolution = 10
#     cap = cv2.VideoCapture(0)  # Use cv2.CAP_DSHOW for Windows to avoid warning messages
#     if not cap.isOpened():
#         print("Cannot open camera")
#         exit()
    
#     h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             print("Cannot capture image. Exiting")
#             break

#         if state == "INIT":
#             Map, SearchStart, SearchGoal = vision.get_occupancy_grid(frame, 0)
#             # img = np.where(Map == -1, 0, 255).astype(np.uint8)   # obstacle = black, free = white
#             # cv2.imwrite('/Users/tiffyg/Downloads/clearances/test.png', img)
#             state = "PLAN"

#         elif state == "PLAN":

#             # filtering
#             x, y, heading = vision.detect_aruco(frame)
            
        

#             #plan path with A*
#             #smooth path
#             #transfer waypoints
#             path_found = navigation.nav(Map, SearchStart, SearchGoal, resolution)
#             if path_found:
#             #     state = "MOVE"
#                 print("Yay")
#             # else:
#             #     state = "ERROR"
#             # break 


#             step = 0
#             if step == 0 : pos_est, P = SearchStart, np.diag([1.0, 1.0, 0.001])
#             step = 1
#             # add the motors' speed from sensor
#             #l_speed, r_speed = _, _
#             #pos_est, P = kalman(pos_est, l_speed, r_speed, P, dt=0.1, x_measured=SearchStart)
            
# #         #elif state == "MOVE":
# #             #follow path
# #             #get the sensors mes

# #             # if goal_reached:
# #             #     state = "DONE"
# #             # elif obstacle_detected:
# #             #     state = "OBST_DETECTED"
    
# #         # elif state == "OBST_DETECTED":
# #         #     #eval if path can still followable
# #         #     if path_still_valid:
# #         #         state = "MOVE"
# #         #     else:
# #         #         state = "REPLAN"
    
# #         # elif state == "REPLAN":
# #         #     #act map
# #         #     # get act pos°
# #         #     # replan path with A*

# #         #     state = "PLAN"
    
# #         # elif state == "DONE":
# #         #     #stop
# #         #     break

# #         # elif state == "ERROR":
# #         #     #stop and signal pbm
# #         #     break

#         cv2.imshow("webcam", frame)
        
        
#         if cv2.waitKey(1) == ord('x'):
#             break
        
#     cap.release()
#     cv2.destroyAllWindows()

async def main_nav(client) -> None:

    #client = ClientAsync()
    node = await client.wait_for_node()  
    await node.lock()  
    await node.wait_for_variables({"motor.left.speed", "motor.right.speed"})  
    print("node locked")
    
    state = "INIT"
    resolution = 10
    cap = cv2.VideoCapture(0)  # Use cv2.CAP_DSHOW for Windows to avoid warning messages

    if not cap.isOpened():  
        print("Cannot open camera")  
        await node.unlock()  
        return

    pos_est = None
    P = np.diag([1.0, 1.0, 0.001])  # Initial covariance matrix

    Map = None
    path = None

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Cannot capture image. Exiting")
                break


            # 2. STATE MACHINE
            if state == "INIT":
                Map, SearchGoal, SearchStart, detected = (
                    vision.get_occupancy_grid(frame, 0)
                )
                old_cam_meas = SearchStart

                pos_est = np.array([
                    SearchStart[0],
                    SearchStart[1],
                    SearchStart[2],  # Assuming initial heading is 0
                ])
                P = np.diag([1.0, 1.0, 0.001])

                state = "PLAN"

            elif state == "PLAN":
                path = navigation.nav(
                    Map, SearchStart, SearchGoal, resolution
                    )
                if path:
                    state = "MOVE"
                else:
                    state = "ERROR"

            elif state == "MOVE":
                # FILTERING 
                l_motor_speed = node["motor.left.speed"]  
                r_motor_speed = node["motor.right.speed"]  
                pos_est, P = localization.update_estim(  
                    frame, pos_est, P, l_motor_speed, r_motor_speed, old_cam_meas  
                )
                # TODO : follow path using estimated position 
                # pos_est cont updated

                pass

            elif state == "REPLAN":
                # update map with new obstacles using current pos°

                pass
    
            elif state == "DONE":
                # stop
                break

            elif state == "ERROR":
                print("Error: No path found or other issue.")
                break

            cv2.imshow("webcam", frame)
                    
            if cv2.waitKey(1) == ord('x'):
                break
                    
            # Laisse l'event loop tdmclient traiter les messages du robot  
            await client.sleep(0.05)  
    finally:  
        # Arrêt des moteurs et libération des ressources  
        await node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})  
        await node.unlock()  
        cap.release()  
        cv2.destroyAllWindows()

if __name__ == "__main__":  
    client = ClientAsync()  
    try:  
        client.run_async_program(lambda: main_nav(client))  
    except NodeLockError:  
        print("Verrou refusé : le robot est déjà utilisé par un autre client.")  
    except KeyboardInterrupt:  
        pass  
    finally:  
        os._exit(0)   # tue le thread réseau de tdmclient