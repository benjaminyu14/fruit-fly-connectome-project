"""Partial observations, episode milestones, and optional training rewards."""

import gymnasium as gym
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.core.world_object import Door, Key

MILESTONES = ("picked_up_key", "opened_door", "success")
DEFAULT_ENV = "MiniGrid-DoorKey-5x5-v0"
CARDINALITIES = (len(OBJECT_TO_IDX), len(COLOR_TO_IDX), len(STATE_TO_IDX))


class DoorKey(gym.Wrapper):
    def __init__(self, env, novelty=0.0, key_bonus=0.0, door_bonus=0.0):
        super().__init__(env)
        image_shape = env.observation_space["image"].shape
        size = int(np.prod(image_shape[:2])) * sum(CARDINALITIES) + 4
        self.observation_space = gym.spaces.Box(0, 1, (size,), dtype=np.float32)
        self.encodings = tuple(np.eye(n, dtype=np.float32) for n in CARDINALITIES)
        self.directions = np.eye(4, dtype=np.float32)
        self.novelty = novelty
        self.key_bonus = key_bonus
        self.door_bonus = door_bonus

    def encode(self, obs):
        image = obs["image"]
        tiles = np.concatenate(
            [encoding[image[..., i]] for i, encoding in enumerate(self.encodings)], axis=-1
        )
        return np.concatenate((tiles.ravel(), self.directions[obs["direction"]]))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.unwrapped
        self.doors = [cell for cell in base.grid.grid if isinstance(cell, Door)]
        self.visited = {tuple(base.agent_pos)}
        self.picked_up_key = False
        self.opened_door = False
        self.task_return = 0.0
        return self.encode(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.unwrapped
        position = tuple(base.agent_pos)
        new_position = position not in self.visited
        new_key = not self.picked_up_key and isinstance(base.carrying, Key)
        new_door = not self.opened_door and any(door.is_open for door in self.doors)
        self.visited.add(position)
        self.picked_up_key |= new_key
        self.opened_door |= new_door
        self.task_return += reward
        info.update(
            picked_up_key=self.picked_up_key,
            opened_door=self.opened_door,
            success=bool(terminated and reward > 0),
            task_reward=reward,
            task_return=self.task_return,
            visited_cells=len(self.visited),
        )
        shaped = reward + self.novelty * new_position + self.key_bonus * new_key
        shaped += self.door_bonus * new_door
        return self.encode(obs), shaped, terminated, truncated, info


def make_env(env_id=DEFAULT_ENV, **kwargs):
    bonuses = {name: kwargs.pop(name, 0.0) for name in ("novelty", "key_bonus", "door_bonus")}
    return DoorKey(gym.make(env_id, **kwargs), **bonuses)
