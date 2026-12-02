import numpy as np
import cv2
from matplotlib import pyplot as plt
import time
from mrproject import vision
from mrproject import navigation
from mrproject import kalman
from mrproject import localization
from tdmclient import ClientAsync, aw
from tdmclient.clientasync import NodeLockError
import os, sys
import asyncio
from mrproject.thymio_control import Trajectory, PurePursuitController
from mrproject.thymio_control import DifferentialDrive

def test() -> None:
    # vision.video_hough_circles()
    # vision.video_detect_aruco()

    # image = cv2.imread("/Users/tiffyg/Downloads/IMG_2404.png")
    
    # while True:
    #     cap = cv2.VideoCapture(0)  # Use cv2.CAP_DSHOW for Windows to avoid warning messages
    #     if not cap.isOpened():
    #         print("Cannot open camera")
    #         exit()

    #     ret, frame = cap.read()
    #     grid, goal, thymio, _ = vision.get_occupancy_grid(frame, 1)
    #     if grid is not None:
    #         img = np.where(grid == -1, 0, 255).astype(np.uint8)
    #         img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    #         if goal is not None:
    #             cv2.circle(img, (int(goal[1]), int(goal[0])), 5, (0, 255, 0), -1)      # green

    #         if thymio is not None:
    #             cv2.circle(img, (int(thymio[1]), int(thymio[0])), 5, (0, 0, 255), -1)  # red

    #         cv2.imshow("occupancy grid", img)
    #     else:
    #         cv2.imshow("camera image", frame)

    #     if cv2.waitKey(1) == ord('x'):
    #                 break
        
    # cap.release()
    # cv2.destroyAllWindows()

    vision.video_hough_circles()


async def main_nav() -> None:
    print('connecting robot')
    client = ClientAsync()
    global node
    node = aw(client.wait_for_node())
    aw(node.lock())
    aw(node.wait_for_variables({"motor.right.speed"}))
    aw(node.wait_for_variables({"motor.left.speed"}))
    aw(node.watch(variables=True))
    print('robot connected')
    
    cap = None
    try:
           # <-- abonnement aux variables  
        # print(list(node.var.keys()))
        # await asyncio.wait_for(  
        #     node.wait_for_variables(),  
        #     timeout=5,  
        # )
        
        

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open camera")
            return
        print('camera opened')

        state = "INIT"
        resolution = 10
        # pos_est = None
        # P = np.diag([1.0, 1.0, 0.001])
        Map = None
        path = None

        #controller initialisation & magic number
        controller = PurePursuitController()
        controller.reset()
        drive = DifferentialDrive()
        #Lwheel = 0.093 #m
        #rwheel = 0.043/2 #m

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot capture image. Exiting")
                break

            if state == "INIT":
                print('current state : INIT')
                Map, SearchGoal, SearchStart, detected = vision.get_occupancy_grid(frame, 0)
                # print('search start', SearchStart)
                x, y, heading = vision.detect_aruco(frame)
                # print('occupancy innit')
                old_cam_meas = (x, y, heading)
                # pos_est = np.array([SearchStart[0], SearchStart[1], SearchStart[2]])
                pos_est = np.array([x, y, heading])
                P = np.diag([1.0, 1.0, 0.001])
                # print('pos_est : ', pos_est)

                state = "PLAN"

            elif state == "PLAN":
                print('current state : PLAN')
                path, map_grid = navigation.nav(Map, SearchStart[:-1], SearchGoal, resolution) ### Why return heading ?
                print('path computed !')
                # navigation.display_map(map_grid, path, SearchStart[:-1], SearchGoal, None)
                state = "MOVE" if path else "ERROR"

            elif state == "MOVE":
                print("current state : MOVE")
                l_motor_speed = node["motor.left.speed"]
                r_motor_speed = node["motor.right.speed"]
                pos_est, P = localization.update_estim(
                    frame, pos_est, P, l_motor_speed, r_motor_speed, old_cam_meas
                )
                # print('motors\' speed',l_motor_speed, r_motor_speed)
                # TODO : suivre le chemin
                traj = Trajectory(path)
                command = controller.compute(pos_est, traj)

                if command.finished == True:
                    state = "DONE"
                    pass
                
                v, omega = drive.clamp_twist(command.v, command.omega)
                vl, vr = drive.wheel_speeds(v, omega)

                await node.set_variables({
                    "motor.left.target":  [drive.aseba_speed(vl)],
                    "motor.right.target": [drive.aseba_speed(vr)],
                })

                
                

            elif state == "REPLAN":
                pass

            elif state == "DONE":
                break

            elif state == "ERROR":
                print("Error: No path found or other issue.")
                break

            cv2.imshow("webcam", frame)
            if cv2.waitKey(1) == ord('x'):
                break

            await client.sleep(0.05)

    finally:
        try:
            await node.set_variables({"motor.left.target": [0],
                                      "motor.right.target": [0]})
        except Exception as e:
            print("Impossible d'arrêter les moteurs :", e)
        try:
            await node.unlock()
        except Exception as e:
            print("Impossible de unlock :", e)
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":   
    try:  
        asyncio.run(main_nav())  
    except NodeLockError:  
        print("Verrou refusé : le robot est déjà utilisé par un autre client.")  
    except KeyboardInterrupt:  
        pass  
    finally:  
        print('finally')
        os._exit(0)   # tue le thread réseau de tdmclient