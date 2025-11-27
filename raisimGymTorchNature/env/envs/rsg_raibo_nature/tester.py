import time

import numpy as np
from ruamel.yaml import YAML, dump, RoundTripDumper
from raisimGymTorchNature.env.bin.rsg_raibo_nature import RaisimGymRaiboNature
from raisimGymTorchNature.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
import raisimGymTorchNature.algo.ppo.module as ppo_module
import os
import math
import torch
import argparse
import pygame
import collections
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# configuration
parser = argparse.ArgumentParser()
parser.add_argument('-w', '--weight_type', help='trained weight type', type=int, default=0)
parser.add_argument('-s', '--seed', help='seed number', type=int, default=0)
parser.add_argument('-v', '--vis_target', help='visualize joint target', action='store_true', default=False)
args = parser.parse_args()

# --- range check ---
if args.weight_type < 0 or args.weight_type > 3:
    parser.error(
        "'-w/--weight' must be in the range 0–3. "
        "(0: proposed, 1: remove_actuator_Joule_loss, 2: remove_foot_collision_loss, 3: remove_grf_smoothness)"
    )
if args.seed < 0 or args.seed > 4:
    parser.error("'-s/--seed' must be in the range 0–4.")

if args.weight_type == 0:
    weight_type = 'proposed'
elif args.weight_type == 1:
    weight_type = 'remove_actuator_Joule_loss'
elif args.weight_type == 2:
    weight_type = 'remove_foot_collision_loss'
elif args.weight_type == 3:
    weight_type = 'remove_grf_smoothness'
visualize_target = args.vis_target

# directories
task_path = os.path.dirname(os.path.realpath(__file__))
home_path = task_path + "/../../../.."

# config
cfg = YAML().load(open(task_path + "/cfg.yaml", 'r'))

# create environment from the configuration file
cfg['environment']['num_envs'] = 1
cfg['environment']['num_threads'] = 1
cfg['environment']['render'] = True
cfg['environment']['randomization']['test_mode'] = False
cfg['environment']['randomization']['terrain_randomization'] = True
cfg['environment']['randomization']['observation_randomization'] = False
cfg['environment']['randomization']['joint_friction_randomization'] = False
cfg['environment']['randomization']['gain_randomization'] = False

env = VecEnv(RaisimGymRaiboNature(home_path + "/rsc", dump(cfg['environment'], Dumper=RoundTripDumper)), cfg['environment'])

# shortcuts
ob_dim = env.num_obs
act_dim = env.num_acts

weight_path = home_path + "/rsc/policy/" + weight_type + "/" + weight_type + "_" + str(args.seed) + "/full_50000.pt"
iteration_number = weight_path.rsplit('/', 1)[1].split('_', 1)[1].rsplit('.', 1)[0]
weight_dir = weight_path.rsplit('/', 1)[0] + '/'

command = np.zeros(3, dtype=np.float32)

if weight_path == "":
    print("Can't find trained weight, please provide a trained weight with --weight switch\n")
else:
    print("Loaded weight from {}\n".format(weight_path))

    pygame.init()
    pygame.joystick.init()
    joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
    for joystick in joysticks:
        print(joystick.get_name())

    n_steps = math.floor(cfg['environment']['max_time'] / cfg['environment']['control_dt'])

    print("Visualizing and evaluating the policy: ", weight_path)
    loaded_graph = ppo_module.GRU_MLP_Actor(ob_dim - 3,
                                            cfg['architecture']['hidden_dim'],
                                            cfg['architecture']['mlp_shape'],
                                            act_dim,
                                            env.num_envs,
                                            'cpu')
    loaded_graph.load_state_dict(torch.load(weight_path, map_location='cpu')['actor_architecture_state_dict'])
    loaded_graph.init_hidden()

    env.load_scaling(weight_dir, int(iteration_number))
    env.turn_on_visualization()
    for i in range(int(iteration_number)):
        env.curriculum_callback()
    env.reset()
    env.set_command(np.zeros(3, dtype=np.float32))

    for step in range(n_steps*2000):
        for event in pygame.event.get():  # User did something.
            if event.type == pygame.JOYBUTTONDOWN:  # If user clicked close.
                if event.button == 0:
                    env.terrain_change()
                    env.reset()
                    print("change env")
                elif event.button == 1:
                    env.reset()
                    print("env reset")
        if len(joysticks) > 0:
            command[0] = -2 * joysticks[0].get_axis(1)
            command[1] = - joysticks[0].get_axis(0)
            command[2] = - joysticks[0].get_axis(3)
        env.set_command(command)

        obs = env.observe(False)
        with torch.no_grad():
            action_ll = loaded_graph.forward(torch.from_numpy(np.expand_dims(obs, axis=0)).cpu()).squeeze(dim=0)
            if visualize_target:
                _, dones = env.step_visualize(action_ll.cpu().detach().numpy())
            else:
                _, dones = env.step(action_ll.cpu().detach().numpy())
                plt.pause(cfg['environment']['control_dt'])
            if np.sum(dones) > 0:
                arg_dones = np.argwhere(dones).flatten()
                loaded_graph.init_by_done(arg_dones)

    env.turn_off_visualization()