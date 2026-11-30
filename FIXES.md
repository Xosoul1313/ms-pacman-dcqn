# What was wrong in v1, and how v2 fixes it

`dcqn_ms_pacman.ipynb` is the original notebook from the course (v1). `dcqn_ms_pacman_v2.ipynb` is the fixed version (v2). v1 is kept unchanged so the two can be compared.

## The main bug: the target network was never updated

DQN uses two copies of the network. The main network is trained. The target network supplies the "what is the next state worth" part of each learning target, and it is refreshed from the main network every so often, which keeps the targets stable.

v1 creates both networks and uses the target network in `Agent.learn()`:

```python
next_q_target=self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
q_target=rewards+(discount_factor*next_q_target*(1-dones))
```

But no line in v1 ever copies the main network's weights into the target network. The target network kept its random starting weights for the whole run, so every learning target was the real reward plus 0.99 times the output of a random network. The agent could learn little beyond the reward right in front of it.

**What it looked like:** the training average rose from 217 to 505 over 544 episodes. That average still included random exploration (ε ≈ 0.07 at the end), and a random player already scores about 307 on this game ([Wang et al., 2016, Table 2](https://arxiv.org/pdf/1511.06581v2)). Played without random moves, the saved v1 agent scored 60.

**The fix** (v2, `Agent` class and training loop): the target network starts as an exact copy of the main network, and is refreshed every 1,000 steps.

```python
def update_target(self):
    self.target_qnetwork.load_state_dict(self.local_qnetwork.state_dict())

# in the training loop
if step % TARGET_UPDATE_EVERY == 0:   # 1,000
    agent.update_target()
```

## Other changes

These are not bugs in the same sense, but each one kept v1 from learning well. v2 follows the standard Atari DQN setup from [Mnih et al., 2015](https://www.nature.com/articles/nature14236).

| Area | v1 | v2 | Why |
|---|---|---|---|
| Input | 1 color frame, resized to 128×128 | Last 4 frames, grayscale, 84×84 | One frame cannot show which way the ghosts are moving |
| Game version | `MsPacmanNoFrameskip-v0` (deprecated); a new move every frame (60 per second) | `ALE/MsPacman-v5`; each move held for 4 frames; up to 30 no-ops at the start | Standard Atari setup; 4× fewer decisions per second of play |
| Network | 4 conv layers with BatchNorm, 3 dense layers | 3 conv layers, 2 dense layers, no BatchNorm (the 2015 DQN network) | BatchNorm used batch statistics while learning and running statistics while playing, and v1 left the target network in training mode |
| Replay memory | `deque` of 10,000 float32 color frame pairs, about 3.9 GB | 100,000 steps stored as bytes, about 3.5 GB | 10× more experience in less memory |
| When learning starts | After 64 steps | After 50,000 random steps | A tiny, highly correlated memory makes early updates unstable |
| Update frequency | Every step | Every 4 steps | Standard DQN setting |
| Loss | MSE on raw rewards | Huber loss on rewards clipped to ±1; gradients clipped at norm 10 | One 1,600-point ghost made huge, unstable updates |
| Exploration | ε × 0.995 per episode | ε falls in a straight line from 1.0 to 0.01 over 250,000 steps | Ties exploration to experience, not episode count |
| End of an episode | The `truncated` flag from `env.step()` was ignored | An episode ends on `terminated` or `truncated`; a lost life also ends the learning target | Correct bootstrapping; the video loop can no longer run forever |
| Stopping and saving | Stopped at a 100-episode average of 500 and saved only then. Printed "solved in 444 episodes" by subtracting 100 | Runs a fixed 2 million steps (8 million frames), tests every 100,000 steps, saves the best and latest models | 500 is barely above random play, and nothing was saved unless that threshold was hit |
| Reported score | Training average, with random moves mixed in | Average of 20 full games by the best saved model, ε = 0.05 | A score that reflects what the trained agent does |

## Testing

Before the full run, v2 was run end to end for 8,000 steps on a CPU to check that every cell works. That checked the checkpoints, score files, learning curve and video, and that training resumes correctly from a checkpoint. The results of the full run are in the README.
