import numpy as np
import pygame
import sys
from collections import deque

class FrameStack:
    def __init__(self, env, k):
        self.env = env
        self.k = k
        self.frames = deque([], maxlen=k)

    def reset(self):
        obs = self.env.reset()
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), reward, done, info


class SnakeGame:
    DIRECTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
    ACTIONS = [0, 1, 2, 3]  # 0: UP, 1: DOWN, 2: LEFT, 3: RIGHT

    def __init__(self, rows=20, cols=20, cell_size=20, render_mode=False):
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.render_mode = render_mode
        self.action_space = len(self.ACTIONS)
        self.observation_space = (rows, cols)
        self.reset()
        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((cols * cell_size, rows * cell_size))
            pygame.display.set_caption("Snake Game with NumPy")
            self.clock = pygame.time.Clock()

    def reset(self):
        self.bg = np.zeros((self.rows, self.cols), dtype=int)
        self.head = self.get_coord()
        self.body = [self.head]
        self.direction = np.random.choice(self.DIRECTIONS)
        self.apple = self.get_coord(value=2)
        self.done = False
        return self._get_obs()

    def get_coord(self, value=1):
        zero_coords = np.argwhere(self.bg == 0)
        if len(zero_coords) == 0:
            return None
        coord = tuple(zero_coords[np.random.choice(len(zero_coords))])
        self.bg[coord] = value
        return coord

    def step(self, action):
        dir_map = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
        new_direction = dir_map[action]
        # Prevent reversing
        if (self.direction, new_direction) in [("UP", "DOWN"), ("DOWN", "UP"), ("LEFT", "RIGHT"), ("RIGHT", "LEFT")]:
            new_direction = self.direction
        self.direction = new_direction

        row, col = self.head
        if self.direction == "UP":
            row -= 1
        elif self.direction == "DOWN":
            row += 1
        elif self.direction == "LEFT":
            col -= 1
        elif self.direction == "RIGHT":
            col += 1

        # Check bounds and self-collision
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols or (row, col) in self.body:
            self.done = True
            reward = -1
            if self.render_mode:
                self.draw()
            return self._get_obs(), reward, self.done, {}

        self.body.insert(0, (row, col))
        self.head = (row, col)

        if self.head == self.apple:
            reward = 1
            self.apple = self.get_coord(value=2)
        else:
            reward = -0.01
            tail = self.body.pop()
            self.bg[tail] = 0

        self.bg[self.head] = 1

        if self.render_mode:
            self.draw()

        return self._get_obs(), reward, self.done, {}

    def _get_obs(self):
        return np.copy(self.bg)

    def draw(self):
        if not self.render_mode:
            return
        self.screen.fill((0, 0, 0))
        for r in range(self.rows):
            for c in range(self.cols):
                if self.bg[r, c] == 1:  # snake
                    pygame.draw.rect(self.screen, (0, 255, 0),
                                     (c*self.cell_size, r*self.cell_size, self.cell_size, self.cell_size))
                elif self.bg[r, c] == 2:  # apple
                    pygame.draw.rect(self.screen, (255, 0, 0),
                                     (c*self.cell_size, r*self.cell_size, self.cell_size, self.cell_size))
        pygame.display.flip()