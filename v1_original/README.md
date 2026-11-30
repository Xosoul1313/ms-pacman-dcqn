# Deep Convolutional Q-Learning for Ms. Pac-Man

> **This is the original v1 write-up, kept as it was.** The fixed version (v2), its results and the v1 vs v2 comparison are in the [main README](../README.md). Every item under [Next steps](#next-steps) below was done in v2; [FIXES.md](../FIXES.md) explains each change.

A Deep Convolutional Q-Network (DCQN), written in PyTorch, that learns to play Ms. Pac-Man from raw screen pixels in Gymnasium's Atari environment. Its 100-episode training average rose from 217 to **505** in 544 episodes, reaching the target of 500. With random exploration switched off, though, the trained agent gets stuck early in the game; [Known issue](#known-issue-the-greedy-agent-gets-stuck) explains why and how to fix it.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/ms-pacman-dcqn/blob/main/v1_original/dcqn_ms_pacman.ipynb)

![Learning curve](learning_curve.png)

## Results

| Metric | Value |
|---|---|
| Environment | `MsPacmanNoFrameskip-v0` (210 × 160 RGB frames, 9 discrete actions) |
| Training episodes | 544 (training stops once the 100-episode average reaches 500) |
| Training time | 4 h 43 min on a Colab T4 GPU (high-RAM runtime) |
| First 100-episode average | 217.4 |
| Final 100-episode average | 504.9 |
| Greedy demo episode (no random moves) | 60 |

The training scores include exploration: during the last 100 episodes, 7–11% of moves were random (epsilon 0.11 → 0.07). The demo video in the notebook uses no random moves at all, and that run scored only 60. The next section explains why.

## Known issue: the greedy agent gets stuck

![Greedy agent, about 1.7x speed](greedy_agent.gif)

With exploration turned off, the agent scores 60 points along the starting corridor, then stops at the same spot in every life until the ghosts catch it. Two things in the code are the likely cause:

1. **The target network is never updated.** `learn()` computes targets with `target_qnetwork` but nothing ever copies the trained weights into it, so the "future value" part of every target comes from a frozen, randomly initialized network. The agent learns which moves earn points right away, but not where points will be later. Once no pellet is close by, it has nothing useful to steer by, and a fixed (greedy) policy can repeat the same choice forever.
2. **The network sees one frame at a time.** A single still image doesn't show which way Ms. Pac-Man or the ghosts are moving.

During training, the random moves kept knocking the agent out of these spots, which is why the training average still climbed. The original DQN paper also evaluated its Atari agents with 5% random moves, but here that would hide the problem rather than fix it. The real fix is item 1 under [Next steps](#next-steps).

## How it works

- **Input:** each 210 × 160 RGB frame is resized to 128 × 128 and scaled to [0, 1].
- **Q-network:** four convolutional layers (table below), each followed by batch normalization and ReLU. The 12,800 features they produce are flattened and passed through fully connected layers of 512 and 256 units, ending in 9 Q-values, one per action. The network has 6.8 million parameters.
- **Experience replay:** the last 10,000 transitions are kept in memory and sampled in random mini-batches of 64. The agent learns after every environment step.
- **Target network:** a second network computes the learning targets (see the known issue above).
- **Exploration:** epsilon-greedy, decaying from 1.0 toward 0.01 by a factor of 0.995 per episode.
- **Training:** Adam optimizer, mean-squared-error loss on the Bellman target.

| Layer | Filters | Kernel | Stride | Output |
|---|---|---|---|---|
| conv1 | 32 | 8 × 8 | 4 | 32 × 31 × 31 |
| conv2 | 64 | 4 × 4 | 2 | 64 × 14 × 14 |
| conv3 | 64 | 3 × 3 | 1 | 64 × 12 × 12 |
| conv4 | 128 | 3 × 3 | 1 | 128 × 10 × 10 |

| Hyperparameter | Value |
|---|---|
| Learning rate | 5e-4 |
| Mini-batch size | 64 |
| Discount factor (gamma) | 0.99 |
| Replay buffer size | 10,000 |
| Epsilon (start / end / decay) | 1.0 / 0.01 / 0.995 per episode |
| Max steps per episode | 10,000 |
| Input size | 3 × 128 × 128 |

## Run it

Use the Colab badge above with a **GPU runtime and high RAM**. The replay memory stores frames as 32-bit floats, so 10,000 transitions take about 3.9 GB of RAM.

To run it locally:

```bash
pip install gymnasium ale-py torch torchvision pillow numpy imageio imageio-ffmpeg
jupyter notebook dcqn_ms_pacman.ipynb
```

`ale-py` 0.9 and later include the Atari game files. The `box2d` and `swig` install lines at the top of the notebook aren't needed for Ms. Pac-Man.

## Files

- `dcqn_ms_pacman.ipynb`: the full implementation (frame preprocessing, network, agent, training loop, video of the trained agent)
- `learning_curve.png`: 100-episode average score during training
- `greedy_agent.gif`: the notebook's demo video, sped up

## What I learned

- How a convolutional network turns raw pixels into action values, and how to work out the flattened size (128 → 31 → 14 → 12 → 10, so 128 × 10 × 10 = 12,800 features).
- Why image-based replay memory is expensive: storing 128 × 128 RGB frames as floats needs about 400 KB per transition.
- That a rising training score isn't the same as a working policy. Watching the greedy agent exposed a bug that the score curve hid.

## Next steps

1. Update the target network: a soft update after each learning step (tau = 1e-3, as in my [Lunar Lander DQN](https://github.com/Xosoul1313/lunar-lander-dqn)) or a full copy every few thousand steps.
2. Feed the network a stack of the last 4 grayscale frames so it can see motion.
3. Store frames as 8-bit integers to cut replay memory use by 4x, which allows a larger buffer.
4. Evaluate over several episodes with a fixed small epsilon and record the score of each one.
5. Save checkpoints to Google Drive so the trained weights outlast the Colab session.

## Notes

- This is not 100% my own code I learned this from "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" By Hadelin De Ponteves and Kirill Eremenko located on Udemy.
- The notebook prints "solved in 444 episodes", which counts the episode where the 100-episode window began. The average first reached 500 at episode 544.
