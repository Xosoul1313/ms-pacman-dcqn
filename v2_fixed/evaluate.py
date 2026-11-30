"""Score the trained Ms. Pac-Man DQN (v2) without retraining.

Usage:
    pip install "gymnasium[atari]>=1.0" ale-py torch numpy
    python evaluate.py                      # 20 games, 5% random moves (the README's test score)
    python evaluate.py --epsilon 0          # no random moves at all
    python evaluate.py --random             # random agent, for a baseline

The network and game setup match dcqn_ms_pacman_v2.ipynb exactly.
"""
import argparse
import os
import random

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)


class Network(nn.Module):
    def __init__(self, action_size):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, action_size)

    def forward(self, state):
        x = state.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def make_env():
    env = gym.make('ALE/MsPacman-v5', frameskip=1)
    env = AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84,
                             terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    return FrameStackObservation(env, 4)


def main():
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument('--weights', default=os.path.join(here, 'best_model.pth'))
    parser.add_argument('--games', type=int, default=20)
    parser.add_argument('--epsilon', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=20_000)
    parser.add_argument('--random', action='store_true', help='play random moves instead')
    args = parser.parse_args()

    random.seed(args.seed)
    env = make_env()
    n_actions = env.action_space.n
    net = None
    if not args.random:
        ckpt = torch.load(args.weights, map_location='cpu', weights_only=True)
        net = Network(n_actions)
        net.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        net.eval()

    scores = []
    for g in range(args.games):
        env.action_space.seed(args.seed + g)
        state, _ = env.reset(seed=args.seed + g)
        score, done = 0.0, False
        while not done:
            if args.random or random.random() < args.epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = net(torch.from_numpy(np.asarray(state)).unsqueeze(0))
                action = int(q.argmax(1).item())
            state, reward, terminated, truncated, _ = env.step(action)
            score += reward
            done = terminated or truncated
        scores.append(score)
        print(f'Game {g + 1:>2}: {score:6.0f}')
    env.close()

    who = 'Random agent' if args.random else f'Agent (epsilon {args.epsilon})'
    print(f'{who}: mean {np.mean(scores):.1f} +/- {np.std(scores):.1f} over {len(scores)} games '
          f'(min {min(scores):.0f}, max {max(scores):.0f})')


if __name__ == '__main__':
    main()
