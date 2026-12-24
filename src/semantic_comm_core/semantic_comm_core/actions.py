import math
import numpy as np
import typing

#constants

FORWARD_SPEED = 0.2
TURN_FORWARD = 0.05
TURN_RATE = 0.4
FORWARD = 0
LEFT = 1
RIGHT = 2
STOP = 3
NUM_ACTIONS = 4

ROBOT_ACTIONS = {

    FORWARD: (FORWARD_SPEED, 0),
    LEFT: (TURN_FORWARD, TURN_RATE),
    RIGHT: (TURN_FORWARD, -TURN_RATE),
    STOP: (0,0)

}

def action_to_velocity(action_id):
    return ROBOT_ACTIONS.get(action_id, ROBOT_ACTIONS[STOP])
        

    

    
    



