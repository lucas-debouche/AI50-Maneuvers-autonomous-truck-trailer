import torch
import numpy as np
import pygame
import gymnasium as gym
import gym_truck_backerupper as gtb
from model import Policy
from gym_truck_backerupper.mdp.wrap_env import GymBackerUpperBackend, TruckMDPEnv
from course_utils import COURSES, DEFAULT_SPEED, apply_easy_params, start_course
from render_utils import W, H, world_to_screen, draw_path, draw_dock, draw_body, draw_hitch_link, HITCH_GAP


model = Policy(15, 1)
model.load_state_dict(torch.load("gym_truck_backerupper/trained_models/policy_im.pt"))
model.eval()

base_env = gym.make("TruckBackerUpper-v0")
backend = GymBackerUpperBackend(base_env, velocity=DEFAULT_SPEED)
env = TruckMDPEnv(backend)

pygame.init()
screen = pygame.display.set_mode((W, H))
clock = pygame.time.Clock()
font = pygame.font.SysFont("consolas", 24)
sim = backend.sim

for course_idx in range(len(COURSES)):
    name, obs, info = start_course(env, backend, course_idx, forward=True)
    done = False
    total_reward = 0.0

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action_t = model(obs_t)
            action = action_t.cpu().numpy().reshape(-1)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

    print(name, total_reward, info.get("success"), info)
env.close()


