"""
jass/training/train_rainbow.py — Rainbow DQN self-play training loop.

Called by train.py when cfg.agent.type == "rainbow".
Do not call this module directly; use:

    python -m jass.training.train configs/rainbow.yaml

Unique to Rainbow (vs. DQN):
  - RainbowDQNAgent: NoisyNet exploration, C51 distributional loss.
  - n-step returns for card play via per-seat sliding deques.

n-step card buffering:
  Each live seat (0 and 2) keeps an independent deque of up to n_step
  (obs, action, reward) tuples. When the deque reaches n_step entries and
  the seat's next turn arrives (providing next_obs), the oldest entry is
  committed to PER with G = Σ_{k=0}^{n-1} γ^k r_{t+k}. At episode end,
  remaining entries are flushed with done=True and partial returns.

Trump transitions are unchanged (single step, done=True, reward patched
retroactively). n_step does not affect trump because (1-done)·γⁿ = 0.
"""

from collections import deque

import mlflow
import torch
from tqdm import tqdm

from jass.agents.rainbow_dqn import RainbowDQNAgent
from jass.buffers import DQNBuffers
from jass.config.base import Config
from jass.constant import Phase
from jass.environment.env import JassEnv
from jass.training.monitor import TrainingMonitor
from jass.training.opponent_pool import OpponentPool
from jass.training.utils import (
    batch_actions,
    buffer_trump_step,
    make_checkpoint_dir,
    on_episode_end,
    post_iteration,
)


def train(cfg: Config):
    train_cfg = cfg.training
    agent_cfg = cfg.agent
    n_step = agent_cfg.n_step
    gamma = agent_cfg.gamma
    num_envs = train_cfg.num_envs

    device = torch.device(train_cfg.device)
    envs = [JassEnv() for _ in range(num_envs)]
    buffers = DQNBuffers.default(cfg.replay_buffer)
    agent = RainbowDQNAgent(
        agent_cfg=agent_cfg,
        network_cfg=cfg.network,
        buffers=buffers,
        device=device,
    )

    # Optional checkpoint resume
    start_episode = 0
    if train_cfg.checkpoint:
        ckpt = torch.load(train_cfg.checkpoint, map_location=device)
        agent.live_net.load_state_dict(ckpt["live_net"])
        agent.target_net.load_state_dict(ckpt["target_net"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        agent._grad_steps = ckpt.get("grad_steps", 0)
        start_episode = ckpt.get("episode", 0)
        tqdm.write(f"Resumed from {train_cfg.checkpoint} (episode {start_episode})")

    pool = OpponentPool(
        agent.snapshot(),
        maxlen=train_cfg.opponent_pool,
        update_interval=train_cfg.opponent_update,
    )
    ckpt_dir = make_checkpoint_dir(train_cfg.checkpoint_dir)
    monitor = TrainingMonitor(
        train_cfg, train_cfg.episodes, initial_episode=start_episode
    )

    # Per-env mutable state
    trump_buf_pos = [{} for _ in range(num_envs)]
    did_schieb = [False] * num_envs
    pending_trick = [{} for _ in range(num_envs)]
    card_step = [0] * num_envs

    # Per-env, per-seat n-step sliding deques for card play.
    # Each entry is (obs_at_play, action, reward_after_trick).
    # Non-live seats (1, 3) are never appended; their deques stay empty.
    nstep_deque = [[deque() for _ in range(4)] for _ in range(num_envs)]

    obs_list = [None] * num_envs
    info_list = [None] * num_envs
    for i, env in enumerate(envs):
        obs_list[i], info_list[i] = env.reset()

    completed_episodes = start_episode

    mlflow.set_experiment(train_cfg.mlflow_experiment)
    with mlflow.start_run(run_name=train_cfg.mlflow_run_name):
        mlflow.log_params(cfg.model_dump())

        while completed_episodes < start_episode + train_cfg.episodes:
            # ---- Select actions for all envs in one batched forward pass ----
            actions = batch_actions(
                obs_list,
                info_list,
                live_fn=lambda obs, ph, masks: agent.select_actions_batch(
                    obs, ph, masks
                ),
                frozen_fn=lambda obs, ph, masks: agent.select_actions_frozen_batch(
                    pool.current, obs, ph, masks
                ),
            )

            newly_completed = 0

            for i in range(num_envs):
                obs = obs_list[i]
                info = info_list[i]
                phase = info["phase"]
                current = info["current_player"]
                is_live = current % 2 == 0
                action = actions[i]

                # ----------------------------------------------------------------
                # Trump phase — unchanged from DQN (n-step does not apply).
                # ----------------------------------------------------------------
                if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B) and is_live:
                    if buffer_trump_step(phase, obs, action, buffers, trump_buf_pos[i]):
                        did_schieb[i] = True

                # ----------------------------------------------------------------
                # Card phase — n-step sliding deque
                #
                # Commit timing: when it is seat k's turn, `obs` is s_{t+n}
                # (the next observation for seat k, n tricks after the oldest
                # deque entry was made). If the deque is full, commit the oldest.
                # ----------------------------------------------------------------
                elif phase == Phase.CARD:
                    if is_live and len(nstep_deque[i][current]) == n_step:
                        s0, a0, _ = nstep_deque[i][current][0]
                        G = sum(
                            r * (gamma**j)
                            for j, (_, _, r) in enumerate(nstep_deque[i][current])
                        )
                        buffers.card.add(
                            obs=s0,
                            action=a0,
                            reward=G,
                            next_obs=obs,
                            done=False,
                            phase=Phase.CARD,
                        )
                        nstep_deque[i][current].popleft()

                obs, reward, terminated, _, info = envs[i].step(action)

                if phase == Phase.CARD:
                    card_step[i] += 1

                    if is_live:
                        pending_trick[i][current] = (obs_list[i], action)

                    if card_step[i] % 4 == 0 or terminated:
                        if terminated:
                            # Add last-trick plays to their deques, then flush all.
                            for seat, (s, a) in pending_trick[i].items():
                                nstep_deque[i][seat].append((s, a, reward))
                            pending_trick[i].clear()

                            zeros = torch.zeros(1681)
                            for seat in range(4):
                                # Flush with partial n-step returns and done=True.
                                while nstep_deque[i][seat]:
                                    s0, a0, _ = nstep_deque[i][seat][0]
                                    G = sum(
                                        r * (gamma**j)
                                        for j, (_, _, r) in enumerate(
                                            nstep_deque[i][seat]
                                        )
                                    )
                                    buffers.card.add(
                                        obs=s0,
                                        action=a0,
                                        reward=G,
                                        next_obs=zeros,
                                        done=True,
                                        phase=Phase.CARD,
                                    )
                                    nstep_deque[i][seat].popleft()
                        else:
                            for seat, (s, a) in pending_trick[i].items():
                                nstep_deque[i][seat].append((s, a, reward))
                            pending_trick[i].clear()

                if terminated:
                    obs, info = on_episode_end(
                        envs[i], agent, monitor, trump_buf_pos[i], did_schieb[i]
                    )
                    trump_buf_pos[i] = {}
                    did_schieb[i] = False
                    card_step[i] = 0
                    pending_trick[i] = {}
                    completed_episodes += 1
                    newly_completed += 1

                obs_list[i] = obs
                info_list[i] = info

            if newly_completed == 0:
                continue

            post_iteration(
                agent,
                pool,
                monitor,
                ckpt_dir,
                completed_episodes,
                newly_completed,
                train_cfg,
                cfg,
                prefix="rainbow",
            )

        monitor.close()

    tqdm.write("Training complete.")
    return agent.live_net
