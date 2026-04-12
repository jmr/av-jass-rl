"""
jass/training/train_dqn.py — DQN self-play training loop (vectorized).

Called by train.py when cfg.agent.type == "dqn".
Do not call this module directly; use:

    python -m jass.training.train configs/dqn_per.yaml
"""

import mlflow
import torch
from tqdm import tqdm

from jass.agents.dqn import DQNAgent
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
    num_envs = train_cfg.num_envs

    device = torch.device(cfg.training.device)
    envs = [JassEnv() for _ in range(num_envs)]
    buffers = DQNBuffers.default(cfg.replay_buffer)
    agent = DQNAgent(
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
        agent._steps_done = ckpt.get("steps_done", 0)
        agent._grad_steps = ckpt.get("grad_steps", 0)
        start_episode = ckpt.get("episode", 0)
        tqdm.write(f"Resumed from {train_cfg.checkpoint} (episode {start_episode})")

    # Opponent pool — deque of frozen QNetwork snapshots
    # As we are doing self-play, the opponent is a past version of the network.
    # Playing against exact version of the live network would introduce cycles
    # where the live network learns to exploit weaknesses of itself.
    # By keeping a pool of past snapshots, we ensure a more stable and diverse learning environment.
    # Everytime, we sample a new opponent from the pool, meaning that we are not always playing against
    # the same opponent, stabilizing the training, preventing overfitting and playing against different
    # levels of difficulty.
    # All envs share a single opponent_net so frozen inferences can be batched.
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
    # Player 0 and 2 in the "live" role, and 1 and 3 in the "frozen opponent" role.
    trump_buf_pos = [{} for _ in range(num_envs)]  # {Phase: buffer write position}
    did_schieb = [False] * num_envs
    pending_trick = [{} for _ in range(num_envs)]  # {seat: (obs, action)}
    waiting_next_turn = [{} for _ in range(num_envs)]  # {seat: (obs, action, reward)}
    card_step = [0] * num_envs

    # Initial reset — bring all envs to trump_0a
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
                # Get variables for the current env step
                obs = obs_list[i]
                info = info_list[i]
                phase = info["phase"]
                current = info["current_player"]
                is_live = current % 2 == 0
                action = actions[i]

                # ----------------------------------------------------------------
                # Trump phase — record transition; done=True, reward patched later.
                # ----------------------------------------------------------------
                if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B) and is_live:
                    if buffer_trump_step(phase, obs, action, buffers, trump_buf_pos[i]):
                        did_schieb[i] = True

                # ----------------------------------------------------------------
                # Card phase — two-level transition buffering
                #
                # pending_trick     : holds (obs, action) until the trick resolves
                #                     and the reward is known.
                # waiting_next_turn : holds (obs, action, reward) until the seat
                #                     plays again — that obs is the correct next_obs.
                #   Last trick: done=True, so next_obs is multiplied by zero in the
                #       Bellman target and is irrelevant. Flush immediately with zeros.
                # ----------------------------------------------------------------
                elif phase == Phase.CARD:
                    # If this seat has a completed transition waiting for next_obs,
                    # the current obs IS that next_obs — store it now.
                    if current in waiting_next_turn[i]:
                        s, a, r = waiting_next_turn[i].pop(current)
                        buffers.card.add(
                            obs=s,
                            action=a,
                            reward=r,
                            next_obs=obs,
                            done=False,
                            phase=Phase.CARD,
                        )

                obs, reward, terminated, _, info = envs[i].step(action)

                if phase == Phase.CARD:
                    card_step[i] += 1

                    if is_live:
                        # If we are the live network, we don't know the reward for this action
                        # until the end of the trick, so we store it in pending_trick.
                        pending_trick[i][current] = (obs_list[i], action)

                    if card_step[i] % 4 == 0 or terminated:
                        for seat, (s, a) in pending_trick[i].items():
                            if terminated:
                                buffers.card.add(
                                    obs=s,
                                    action=a,
                                    reward=reward,
                                    next_obs=torch.zeros_like(s),
                                    done=True,
                                    phase=Phase.CARD,
                                )
                            else:
                                waiting_next_turn[i][seat] = (s, a, reward)
                        pending_trick[i].clear()

                if terminated:
                    obs, info = on_episode_end(
                        envs[i], agent, monitor, trump_buf_pos[i], did_schieb[i]
                    )
                    trump_buf_pos[i] = {}
                    did_schieb[i] = False
                    card_step[i] = 0
                    pending_trick[i] = {}
                    waiting_next_turn[i] = {}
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
                prefix="dqn",
                extra_checkpoint_keys={"steps_done": agent._steps_done},
            )

        monitor.close()

    tqdm.write("Training complete.")
    return agent.live_net
