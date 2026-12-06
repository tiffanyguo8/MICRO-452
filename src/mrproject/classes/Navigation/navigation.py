import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from heapq import heappush, heappop
import cv2


def heuristic(a, b):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)


def grid_search_oct(map_grid, S, G):
    
    came_from = {}     
    g_costs = {S: 0}    
    explored = set()    
    open_set = [(heuristic(S, G), 0, S)]  
    print(G)
    while open_set: 
        current_f_cost, current_g_cost, current_pos = heappop(open_set)

        explored.add(current_pos)
        if current_pos == G: 
            print('break')
            break

        neighbors = [
            (current_pos[0]-1, current_pos[1]),  
            (current_pos[0]+1, current_pos[1]),  
            (current_pos[0], current_pos[1]-1),  
            (current_pos[0], current_pos[1]+1),  
            (current_pos[0]-1, current_pos[1]-1),  
            (current_pos[0]-1, current_pos[1]+1),  
            (current_pos[0]+1, current_pos[1]-1),  
            (current_pos[0]+1, current_pos[1]+1)   
        ]

        for neighbor in neighbors: 
            if (0 <= neighbor[0] < map_grid.shape[0]) and (0 <= neighbor[1] < map_grid.shape[1]): 
                if map_grid[neighbor[0], neighbor[1]] != -1:
                    if neighbor[0] != current_pos[0] and neighbor[1] != current_pos[1]:
                        dx = neighbor[0] - current_pos[0]
                        dy = neighbor[1] - current_pos[1]
                        if map_grid[current_pos[0] + dx, current_pos[1]] == -1 or map_grid[current_pos[0], current_pos[1] + dy] == -1: 
                            continue
                        move_cost = np.sqrt(2)
                    else: 
                        move_cost = 1

                    tentative_g_cost = current_g_cost + move_cost  + map_grid[neighbor[0], neighbor[1]]  

                    if neighbor not in g_costs or tentative_g_cost < g_costs[neighbor]:
                        g_costs[neighbor] = tentative_g_cost
                        came_from[neighbor] = current_pos
                        f_cost = tentative_g_cost + heuristic(neighbor, G)
                        heappush(open_set, (f_cost, tentative_g_cost, neighbor))
                        
    if current_pos == G:
        path = []
        while current_pos != S:
            path.append(current_pos)
            current_pos = came_from[current_pos]
        path.append(S)
        path.reverse()
        return path, explored
    else:
        return None, explored


def grid_to_world(path, resolution, origin_x, origin_y):
    waypoints = []
    for row, col in path:
        x = origin_x + (col + 0.5) * resolution
        y = origin_y - (row + 0.5) * resolution
        waypoints.append((x, y))
    return waypoints


def nav(map_grid, S, G, resolution):

    path, explored = grid_search_oct(map_grid, S, G)

    if path :
        print("Path length =", len(path)-1, "\n", path)
        waypoints = grid_to_world(path, resolution, 0, 0)
    else:
        waypoints = []
        print("No path found with A*")
    return path, waypoints, map_grid
    

def display_path_only(map_grid, path, positions, start, goal, thymio=None):

    img = np.where(map_grid == -1, 0, 255).astype(np.uint8)

    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if path is not None and len(path) > 0:
        points = np.array(
            [[col, row] for row, col in path],
            dtype=np.int32
        ).reshape((-1, 1, 2))

        cv2.polylines(
            img, [points], False, (255, 0, 0), 2
        )

    if positions is not None and len(positions) > 1:
        points = np.array(
            [[col, row] for row, col in positions],
            dtype=np.int32
        ).reshape((-1, 1, 2))
        cv2.polylines(img, [points], False, (0, 165, 255), 2)

    if start is not None:
        cv2.circle(
            img, (int(start[1]), int(start[0])),
            5, (0, 0, 255), -1
        )

    if goal is not None:
        cv2.circle(
            img, (int(goal[1]), int(goal[0])),
            5, (0, 255, 0), -1
        )

    if thymio is not None:
        cv2.circle(
            img, (int(thymio[1]), int(thymio[0])),
            5, (0, 165, 255), -1
        )

    cv2.imshow("Navigation path", img)
    return img