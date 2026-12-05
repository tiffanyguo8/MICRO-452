import numpy as np
import cv2
from matplotlib import pyplot as plt
import time
from mrproject import vision_bis
from mrproject import navigation
from mrproject import kalman
from mrproject import localization
from avoidance_bis import *
from tdmclient import ClientAsync, aw
from tdmclient.clientasync import NodeLockError
import os, sys
import asyncio
from mrproject.thymio_control import Trajectory, PurePursuitController
from mrproject.thymio_control import DifferentialDrive

PX_TO_MM = 1.0   # 1 px = 1 mm -> arene 1.92 x 1.08 m (a calibrer)
RES = 10         # px par cellule de la grille

def cells_to_mm(row, col, heading):
    """(row, col) de la grille -> (x, y) monde en mm, y vers le haut."""
    return np.array([(col + 0.5) * RES * PX_TO_MM,
                     -(row + 0.5) * RES * PX_TO_MM,
                     heading])

def mm_to_cells(x, y, heading):
    """(x, y) monde en mm, y vers le haut -> (row, col) de la grille."""
    s = RES * PX_TO_MM
    col = int(np.floor(x / s))
    row = int(np.floor(-y / s))
    return (row, col, heading)

def aseba_to_mm_s(unit):
    """Unite moteur Aseba -> mm/s (500 unites = 0.20 m/s = 200 mm/s)."""
    return float(unit) * 0.4

def test() -> None:
    vision_bis.video_hough_circles()
    # vision.video_detect_aruco()

    # image = cv2.imread("/Users/tiffyg/Downloads/IMG_2404.png")
    
    # cap = cv2.VideoCapture(0)  # Use cv2.CAP_DSHOW for Windows to avoid warning messages
    # if not cap.isOpened():
    #     print("Cannot open camera")
    #     exit()

    # while True:
    #     ret, frame = cap.read()
    #     grid, goal, thymio, _ = vision.get_occupancy_grid(frame, 1)
    #     if grid is not None:
    #         grid = np.flipud(grid)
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

    # vision.video_hough_circles()
    # vision.video_detect_aruco()


async def main_nav_bis() -> None:
    print('connecting robot')
    client = ClientAsync()
    global node
    node = aw(client.wait_for_node())
    # await node.lock()
    # await node.wait_for_variables()
    # await node.watch(variables=True)
    aw(node.lock())
    aw(node.wait_for_variables({"motor.right.speed"}))
    aw(node.wait_for_variables({"motor.left.speed"}))
    # aw(node.wait_for_variables({"prox.horizontal"}))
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
        print('Bon main')

        state = "INIT"
        resolution = RES
        # pos_est = None
        # P = np.diag([1.0, 1.0, 0.001])
        Map = None
        path_real = None
        path_cells = None
        img_detected = False
        thymio_detected = False
        markers = []

        #controller initialisation & magic number
        controller = PurePursuitController()
        controller.reset()
        drive = DifferentialDrive()
        #Lwheel = 0.093 #m
        #rwheel = 0.043/2 #m
        # step = 0
        while True:
        # while step < 50:
        #     step+=1
            ret, frame = cap.read()
            if not ret:
                print("Cannot capture image")
                continue

            if state == "INIT":
                positions = []
                print('current state : INIT')
                while img_detected is False or len(markers)<6:
                    ret, frame = cap.read()
                    markers, img_detected = vision_bis.detect_markers(frame)
                    print(len(markers))
                    Map, SearchGoal = vision_bis.get_grid_and_goal(frame, markers, clearance=100)
                    await client.sleep(0.1)
                if Map is None or SearchGoal is None:
                    print("INIT: marqueurs 0/1/2/3 ou 8 non detectes")
                    state = "ERROR"
                SearchStart, _ = vision_bis.get_thymio_position(markers)
                if SearchStart is None:
                    print("INIT: thymio non detecte")
                    state = "ERROR"
                else:
                    pos_est = cells_to_mm(*SearchStart)
                    P = np.diag([100.0, 100.0, 0.01])
                    t_step = 0
                    state = "PLAN"

            elif state == "PLAN":
                print('current state : PLAN')
                print(SearchGoal)
                S, G = SearchStart[:-1], SearchGoal
                print("grid shape", Map.shape, "S", S, "G", G)
                print("map[S] =", Map[S], " map[G] =", Map[G])   # both should be 0
                print("free neighbours of S:", int((Map[max(S[0]-1,0):S[0]+2, max(S[1]-1,0):S[1]+2] == 0).sum()))
                print("circles:", vision_bis.hough_circles(frame))
                path_cells, path_real, map_grid = navigation.nav(Map, S, G, resolution) 
                print('path computed !')
                # navigation.display_map(map_grid, path, SearchStart[:-1], SearchGoal, None)
                # navigation.display_path_only(Map, path_cells, positions, S, G, S)
                if path_real and len(path_real) >= 2:
                    traj = Trajectory(np.asarray(path_real) * PX_TO_MM * 1e-3)
                    controller.reset()
                    old_t = time.monotonic()
                    state = "MOVE"
                else:
                    state = "ERROR"

            elif state == "MOVE":
                t1 = time.monotonic()
                proximity, obstacle = sensors_val(node)
                t2 = time.monotonic()
                print(t2 - t1)
                positions.append(mm_to_cells(*pos_est)[:-1])
                # print("current state : MOVE")
                pos_meas = None
                if t_step%4==0:
                    markers, img_detected= vision_bis.detect_markers(frame)
                    thymio_cell, thymio_detected = vision_bis.get_thymio_position(markers)
                    # print(thymio_cell)
                    # if not img_detected:
                    #     state = "LOCAL_NAV"
                    #     print('')
                    #     continue
                    if not thymio_detected and img_detected:
                        await node.set_variables({
                            "motor.left.target":  [drive.aseba_speed(0)],
                        "motor.right.target": [drive.aseba_speed(0)],
                        })
                        state = "KIDNAPPING"
                        continue
                    # navigation.display_path_only(Map, path_cells, S, G, thymio_cell[:-1])
                    _ = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))
                    # navigation.display_path_only(Map, path_cells, S, G, pos_est)
                    if thymio_cell is not None:
                        pos_meas = cells_to_mm(*thymio_cell)
                t_step+=1
                l_motor_speed = aseba_to_mm_s(node.var["motor.left.speed"][0])
                r_motor_speed = aseba_to_mm_s(node.var["motor.right.speed"][0])
                # print('motors speed : ', l_motor_speed, r_motor_speed)
                # print('pos_est : ', pos_est)
                curr_t = time.monotonic()
                dt = curr_t - old_t
                old_t = curr_t
                # print('dt : ', dt)
                pos_est, P = localization.update_estim(
                    pos_est, P, r_motor_speed, l_motor_speed, pos_meas, dt=dt
                )

                # if obstacle:
                #     print('obstacle')
                #     state = 'AVOIDANCE'
                #     continue

                # else:
                #     command = controller.compute(
                #         (pos_est[0] * 1e-3, pos_est[1] * 1e-3, pos_est[2]), traj
                #     )

                #     if command.finished:
                #         state = "DONE"

                #     v, omega = drive.clamp_twist(command.v, command.omega)
                #     # print(v, omega)
                #     vl, vr = drive.wheel_speeds(v, omega)
                #     # print(vl, vr)
                #     await node.set_variables({
                #         "motor.left.target":  [drive.aseba_speed(vl)],
                #         "motor.right.target": [drive.aseba_speed(vr)],
                #     })
                command = controller.compute(
                    (pos_est[0] * 1e-3, pos_est[1] * 1e-3, pos_est[2]), traj
                )
                if command.finished:
                    state = "DONE"

                v, omega = drive.clamp_twist(command.v, command.omega)
                vl, vr = drive.wheel_speeds(v, omega)

                if obstacle:
                    vl, vr = avoid_obstacle(proximity, vl, vr)

                await node.set_variables({
                    "motor.left.target":  [drive.aseba_speed(vl)],
                    "motor.right.target": [drive.aseba_speed(vr)],
                })

                
            elif state == "KIDNAPPING":
                img = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))
                cv2.imwrite('trajectory_before_kidnapping.png', img)
                print('current state : KIDNAPPING')
                while not thymio_detected:
                    ret, frame = cap.read()
                    markers, img_detected = vision_bis.detect_markers(frame)
                    t_step2 = 0
                    if t_step2 % 4 == 0:
                        t_step2 += 1
                        _ = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))
                    thymio_cell, thymio_detected = vision_bis.get_thymio_position(markers)
                    await client.sleep(0.1)
                state = "INIT"
                continue

            elif state == "AVOIDANCE":
                print('current state : AVOIDANCE')
                # await node.set_variables({
                #         "motor.left.target":  [0],
                #         "motor.right.target": [0],
                #     })
                vl, vr = avoid_obstacle(proximity, l_motor_speed, r_motor_speed)
                print('speed :', vl, vr)
                await node.set_variables({
                        "motor.left.target":  [drive.aseba_speed(vl)],
                        "motor.right.target": [drive.aseba_speed(vr)],
                    })
                state = "MOVE"
                continue

            elif state == "DONE":
                img = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))
                cv2.imwrite('final_trajectory.png', img)
                print('current state : DONE')
                break

            elif state == "ERROR":
                print("Error: No path found or other issue.")
                break

            cv2.imshow("webcam", frame)
            if cv2.waitKey(1) == ord('x'):
                break

            #await client.sleep(0.05)

    finally:
        print('entered finally block')
        try:
            await node.set_variables({"motor.left.target": [0],
                                      "motor.right.target": [0]})
            print('speed reset')
        except Exception as e:
            print("Impossible d'arrêter les moteurs :", e)
        try:
            await node.unlock()
            print('node unlocked')
        except Exception as e:
            print("Impossible de unlock :", e)
        if cap is not None:
            cap.release()
            print('cap released')
        cv2.destroyAllWindows()


if __name__ == "__main__":   
    try:  
        print('Nous sommes dans le main_bis')
        asyncio.run(main_nav_bis())  
    except NodeLockError:  
        print("Verrou refusé : le robot est déjà utilisé par un autre client.")  
    except KeyboardInterrupt:  
        pass  
    finally:  
        print('finally')
        os._exit(0)   # tue le thread réseau de tdmclient