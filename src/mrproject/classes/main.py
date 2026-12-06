import numpy as np
import cv2
import time
import classes.vision as vision
import classes.Navigation.navigation as navigation
import classes.localization as localization
from classes.avoidance_bis import *
from tdmclient import ClientAsync, aw
from tdmclient.clientasync import NodeLockError
import os, sys
import asyncio
from classes.thymio_control import Trajectory, PurePursuitController
from classes.thymio_control import DifferentialDrive

PX_TO_MM = 1.0   # 1 px = 1 mm -> arene 1.92 x 1.08 m (a calibrer)
RES = 10         # px par cellule de la grille

def test():
    vision.video_hough_circles()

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
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open camera")
            return
        print('camera opened')

        state = "INIT"
        resolution = RES

        Map = None
        path_real = None
        path_cells = None
        img_detected = False
        thymio_detected = False
        markers = []
        path_mask = None

        #controller initialisation & magic number
        controller = PurePursuitController()
        controller.reset()
        drive = DifferentialDrive()
        #Lwheel = 0.093 #m
        #rwheel = 0.043/2 #m

        while True:

            ret, frame = cap.read()
            if not ret:
                print("Cannot capture image")
                continue

            if state == "INIT":
                positions = []
                print('current state : INIT')
                while img_detected is False or len(markers)<6:
                    ret, frame = cap.read()
                    markers, img_detected = vision.get_markers(frame)
                    print(len(markers))
                    Map, SearchGoal = vision.get_grid_and_goal(frame, markers, clearance=100)
                    await client.sleep(0.1)
                if Map is None or SearchGoal is None:
                    print("INIT: marqueurs 0/1/2/3 ou 8 non detectes")
                    state = "ERROR"
                SearchStart, _ = vision.get_thymio_position(markers)
                if SearchStart is None:
                    print("INIT: thymio non detecte")
                    state = "ERROR"
                else:
                    pos_est = cells_to_mm(*SearchStart)
                    P = np.diag([100.0, 100.0, 0.01])
                    t_step = 0
                    state = "PLAN"

            elif state == "PLAN":
                S, G = SearchStart[:-1], SearchGoal
                path_cells, path_real, map_grid = navigation.nav(Map, S, G, resolution) 
                print('path computed !')

                # add overlay to frame
                path_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                for x, y in path_real:
                    cx, row = int(x / PX_TO_MM), int(-y / PX_TO_MM)
                    cv2.rectangle(path_mask, (cx - 5, row - 5), (cx + 4, row + 4), 255, -1)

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
                positions.append(mm_to_cells(*pos_est)[:-1])

                pos_meas = None
                if t_step % 4 == 0:
                    markers, img_detected= vision.get_markers(frame)
                    thymio_cell, thymio_detected = vision.get_thymio_position(markers)
                    
                    if not thymio_detected and img_detected:
                        await node.set_variables({
                            "motor.left.target":  [drive.aseba_speed(0)],
                            "motor.right.target": [drive.aseba_speed(0)],
                        })
                        state = "KIDNAPPING"
                        continue

                    _ = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))

                    if thymio_cell is not None:
                        pos_meas = cells_to_mm(*thymio_cell)
                t_step+=1
                l_motor_speed = aseba_to_mm_s(node.var["motor.left.speed"][0])
                r_motor_speed = aseba_to_mm_s(node.var["motor.right.speed"][0])
                
                curr_t = time.monotonic()
                dt = curr_t - old_t
                old_t = curr_t

                pos_est, P = localization.update_estim(
                    pos_est, P, r_motor_speed, l_motor_speed, pos_meas, dt=dt
                )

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
                    markers, img_detected = vision.get_markers(frame)
                    t_step2 = 0
                    if t_step2 % 4 == 0:
                        t_step2 += 1
                        _ = navigation.display_path_only(Map, path_cells, positions , S, G, mm_to_cells(*pos_est))
                    thymio_cell, thymio_detected = vision.get_thymio_position(markers)
                    await client.sleep(0.1)
                state = "INIT"
                continue

            elif state == "AVOIDANCE":
                print('current state : AVOIDANCE')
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

            display = frame.copy()
            if path_mask is not None:
                m = path_mask > 0
                display[m] = (display[m] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)

            if len(positions) > 1:
                trail = np.zeros(frame.shape[:2], dtype=np.uint8)
                pts = np.array([[(c + 0.5) * RES, (r + 0.5) * RES] for r, c in positions], dtype=np.int32)
                cv2.polylines(trail, [pts], False, 255, RES)
                m2 = trail > 0
                display[m2] = (display[m2] * 0.5 + np.array([0, 255, 255]) * 0.5).astype(np.uint8)

            cv2.imshow("webcam", display)
            if cv2.waitKey(1) == ord('x'):
                break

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
        asyncio.run(main_nav_bis())  
    except NodeLockError:  
        print("Verrou refusé : le robot est déjà utilisé par un autre client.")  
    except KeyboardInterrupt: 
        pass 
    finally: 
        print('finally') 
        os._exit(0)   # tue le thread réseau de tdmclient 