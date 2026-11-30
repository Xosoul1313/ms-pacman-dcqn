# Deep Convolutional Q-Learning for Ms. Pac-Man

A Deep Q-Network (DQN) in PyTorch that learns to play Ms. Pac-Man from raw screen pixels. The current version, **v2**, averages **1,478 points** over 20 test games. A random player averages 257 in the same setup.

v2 fixes a bug in my first version (v1): its target network was never updated. With no random moves at all, v1 scored 60 and got stuck in the first corridor. v2 averages **1,812** with no random moves, and its lowest game scored 1,010.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/ms-pacman-dcqn/blob/main/v2_fixed/dcqn_ms_pacman_v2.ipynb)

<p align="center">
  <img src="v2_fixed/agent.gif" width="320" alt="The v2 agent playing Ms. Pac-Man">
  <br>
  <em>v2, best saved model, one test game: 1,350 points (real-time speed)</em>
</p>

## Results (v2)

| Test | Average score | Lowest | Highest |
|---|---|---|---|
| **20 games with 5% random moves** (the standard DQN test) | **1,478** ± 772 | 770 | 4,270 |
| 20 games with no random moves | 1,812 ± 402 | 1,010 | 2,450 |
| Random agent, same 20 games | 257 ± 128 | 110 | 620 |

The first row is the notebook's own final test of the best saved model ([`final_results.json`](v2_fixed/final_results.json)). The other two rows come from [`evaluate.py`](v2_fixed/evaluate.py), using the same saved model and the same 20 game seeds.

- **Training:** 2 million agent steps (8 million game frames, 2,783 games), about 1 h 45 min on a Colab T4 GPU.
- **Best model:** saved at step 1.5 million, where it had the highest test average during training (1,506 over 5 games).
- **Training average:** the 100-game average peaked at 1,664 and ended at 1,527.

![v2 learning curve](v2_fixed/learning_curve.png)

Light blue: each training game. Blue: average of the last 100 games. Black: test average of 5 games, every 100,000 steps.

## v1 vs v2

<table>
  <tr>
    <th>v2 (fixed): 1,350 points</th>
    <th>v1 (original): 60 points</th>
  </tr>
  <tr>
    <td><img src="v2_fixed/agent.gif" width="320" alt="v2 agent"></td>
    <td><img src="v1_original/greedy_agent.gif" width="320" alt="v1 agent stuck in the first corridor"></td>
  </tr>
  <tr>
    <td>Best model, 5% random moves, real-time speed. It clears most of the pellets in the first maze.</td>
    <td>No random moves, about 1.7× speed. It stops at the same spot in every life until a ghost catches it.</td>
  </tr>
</table>

| | v1 (original) | v2 (fixed) |
|---|---|---|
| Score with no random moves | 60 in its one demo game, stuck | **1,812** average over 20 games |
| Test score, 20 games, 5% random moves | Not measured | **1,478** |
| Best 100-game training average | 505 | **1,664** |
| Training games until the 100-game average passed 500 | 544 | **396** |
| Training time on a Colab T4 | 4 h 43 min | **about 1 h 45 min** |
| Target network | **Never updated (the bug)** | Copied from the main network every 1,000 steps |
| What the network sees | 1 color frame, 128 × 128 | Last 4 grayscale frames, 84 × 84 |
| Replay memory | 10,000 steps as 32-bit floats, 3.9 GB | 100,000 steps as bytes, 3.5 GB |
| Network size | 6.8 million parameters | 1.7 million parameters |
| Trained model kept | No: saved only to the temporary Colab session | Yes: [`best_model.pth`](v2_fixed/best_model.pth) |

![v1 vs v2 training average](v1_vs_v2_training.png)

v1's training average was still rising when it stopped, because v1 was set to stop as soon as the 100-game average reached 500. Its score came from the random exploration moves, not from a working policy: with those moves turned off, the agent got stuck. v2's average passed 500 at game 396 and kept improving to about 1,500.

The original v1 notebook, video, learning curve and write-up are kept unchanged in [`v1_original/`](v1_original/).

## The fix

DQN trains two copies of the network. The main network learns, and the **target network** supplies the "how good is the next state" part of each learning target. The target network has to be refreshed from the main network every so often.

v1 created a target network and used it in `learn()`, but no line ever copied the trained weights into it:

```python
# v1: the target network keeps its random starting weights for the whole run
next_q_target = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
q_target = rewards + (discount_factor * next_q_target * (1 - dones))
```

So every learning target was the real reward plus 0.99 times the output of a random network. The agent could learn which move earns a point right away, but not where points would be later. Once no pellet was close by, it had nothing useful to steer by, and with no random moves it repeated the same choice forever.

v2 starts the target network as an exact copy of the main network and refreshes it every 1,000 steps:

```python
def update_target(self):
    self.target_qnetwork.load_state_dict(self.local_qnetwork.state_dict())

# in the training loop
if step % TARGET_UPDATE_EVERY == 0:   # 1,000
    agent.update_target()
```

v2 also moves to the standard Atari DQN setup: 4 stacked frames so the agent can see motion, rewards clipped to ±1, Huber loss, a 10× larger replay memory stored as bytes, and testing of a saved model instead of reporting a training average. [FIXES.md](FIXES.md) lists every change and why it was made.

## How v2 works

- **Game:** `ALE/MsPacman-v5`. Each move is held for 4 frames, each game starts with up to 30 random no-op frames, and the game repeats the previous move 25% of the time ("sticky actions", the standard Atari benchmark setting).
- **Input:** the last 4 frames, grayscale, resized to 84 × 84, stored as bytes (0 to 255) and scaled to 0 to 1 inside the network.
- **Network:** the network from DeepMind's 2015 DQN paper: three convolutional layers and two fully connected layers, ending in 9 Q-values, one per move.
- **Learning:** experience replay, a target network refreshed every 1,000 steps, Huber loss on rewards clipped to ±1, gradients clipped at norm 10. Losing a life ends the learning target, but the game continues.
- **Exploration:** fully random for the first 50,000 steps, then epsilon falls in a straight line from 1.0 to 0.01 over 250,000 steps.
- **Testing:** every 100,000 steps the agent plays 5 full games with 5% random moves. The best and latest models are saved to Google Drive.

| Layer | Filters | Kernel | Stride | Output |
|---|---|---|---|---|
| conv1 | 32 | 8 × 8 | 4 | 32 × 20 × 20 |
| conv2 | 64 | 4 × 4 | 2 | 64 × 9 × 9 |
| conv3 | 64 | 3 × 3 | 1 | 64 × 7 × 7 |
| fc1 | | | | 512 |
| fc2 | | | | 9 |

| Hyperparameter | Value |
|---|---|
| Total training | 2,000,000 agent steps (8 million frames) |
| Optimizer, learning rate | Adam, 1e-4 |
| Mini-batch size | 32 |
| Discount factor (gamma) | 0.99 |
| Replay memory | 100,000 steps |
| Random steps before learning | 50,000 |
| Learn every | 4 steps |
| Target network refresh | every 1,000 steps |
| Epsilon | 1.0 → 0.01 over 250,000 steps |
| Test epsilon | 0.05 |

## Run it

**Train in Colab:** use the badge above and pick a GPU runtime (Runtime > Change runtime type > T4 GPU). The notebook saves checkpoints and results to `MyDrive/ms-pacman-dcqn` on your Google Drive. Training takes about 1 h 45 min on a T4. If Colab disconnects, rerun the cells above the training cell, set `RESUME = True` and run it to continue from the last checkpoint.

**Score the trained model without training:**

```bash
pip install "gymnasium[atari]>=1.0" ale-py torch numpy
python v2_fixed/evaluate.py                # 20 games, 5% random moves
python v2_fixed/evaluate.py --epsilon 0    # no random moves
python v2_fixed/evaluate.py --random       # random agent, for comparison
```

It runs on a CPU in about a minute.

## Files

```
├── README.md                     this page
├── FIXES.md                      what was wrong in v1 and every change in v2
├── v1_vs_v2_training.png         training average, v1 vs v2
├── v2_fixed/
│   ├── dcqn_ms_pacman_v2.ipynb   the notebook, with the full training log and outputs
│   ├── best_model.pth            trained weights (step 1.5 million)
│   ├── evaluate.py               scores the trained model, or a random agent
│   ├── final_results.json        the 20-game test: every score, mean, std, min, max
│   ├── train_scores.csv          score of every training game
│   ├── eval_scores.csv           test average every 100,000 steps
│   ├── learning_curve.png
│   ├── agent.gif                 one test game
│   └── agent.mp4                 the same game as a video
└── v1_original/                  v1, unchanged
    ├── README.md                 the original write-up
    ├── dcqn_ms_pacman.ipynb
    ├── learning_curve.png
    └── greedy_agent.gif
```

## What I learned

- A rising training score can hide a broken agent. v1's training average kept climbing while the agent itself was stuck. Only watching it play without random moves showed the problem.
- Why DQN needs a target network, and what happens without one: the learning targets come from a network that never learns.
- Scores should come from a saved model tested over many games, not from a training average with random moves mixed in.
- The standard Atari setup made training both better and cheaper: v2 trained in about a third of v1's time, used a smaller network, and stored 10× more experience in less memory.

## Credits

- v1 follows the course "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" by Hadelin de Ponteves and Kirill Eremenko on Udemy.
- v2 follows the Atari DQN setup from [Mnih et al., 2015, "Human-level control through deep reinforcement learning"](https://www.nature.com/articles/nature14236).
- I used Claude (Anthropic's AI assistant) to help find the bug. I rewrote the notebook, trained v2 in Colab, and every result on this page comes from that run and its saved model.
