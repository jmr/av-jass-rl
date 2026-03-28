"""
jass/training/train_ppo.py — PPO self-play training loop.

Called by train.py when cfg.agent.type == "ppo".
Do not call this module directly; use:

    python -m jass.training.train configs/ppo.yaml
"""

import random
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from jass.config.base import Config
from jass.constant import Phase
from jass.environment.env import JassEnv
from jass.networks.actor_critic import ActorCritic
from jass.buffers.ppo_card import CardRolloutBuffer
from jass.buffers.ppo_trump import TrumpRolloutBuffer
from jass.training.ppo_rollout import RolloutCollector


def train(cfg: Config):
    agent_cfg = cfg.agent
    train_cfg = cfg.training

    assert cfg.actor_critic_network is not None, (
        "PPO requires actor_critic_network section in config"
    )

    device = torch.device(train_cfg.device)

    net = ActorCritic(cfg.actor_critic_network).to(device)

    # Two separate optimizers let us tune the learning rate of the actor and
    # critic independently.  The critic typically benefits from a higher LR
    # since it only needs to fit a scalar value, while the actor must stay
    # close to the old policy (PPO clipping).
    optimizer_actor = torch.optim.Adam(
        list(net.trump_actor.parameters()) + list(net.card_actor.parameters()),
        lr=agent_cfg.lr_actor,
    )
    optimizer_critic = torch.optim.Adam(
        list(net.trump_critic.parameters()) + list(net.card_critic.parameters()),
        lr=agent_cfg.lr_critic,
    )

    # Optional checkpoint resume
    start_episode = 0
    if train_cfg.checkpoint:
        ckpt = torch.load(train_cfg.checkpoint, map_location=device)
        net.load_state_dict(ckpt["net"])
        optimizer_actor.load_state_dict(ckpt["optimizer_actor"])
        optimizer_critic.load_state_dict(ckpt["optimizer_critic"])
        start_episode = ckpt.get("episode", 0)
        tqdm.write(f"Resumed from {train_cfg.checkpoint} (episode {start_episode})")

    # Opponent pool: a rotating set of frozen network snapshots used as the
    # opponent during rollout collection.  Playing against past versions of
    # itself (instead of always the latest) stabilises training — the agent
    # cannot exploit a single fixed opponent and must learn a robust policy.
    opponent_pool: deque = deque(maxlen=train_cfg.opponent_pool)
    opponent_pool.append(net.snapshot())
    opponent_net = opponent_pool[-1]

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_dir = Path(train_cfg.checkpoint_dir) / timestamp
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    envs = [JassEnv() for _ in range(train_cfg.num_envs)]
    collector = RolloutCollector(envs, device)

    # Separate merged buffers for card (GAE) and trump (Monte-Carlo).
    card_rollout = CardRolloutBuffer()
    trump_rollout = TrumpRolloutBuffer()

    completed_episodes = start_episode
    update_losses: dict[str, list[float]] = defaultdict(list)

    mlflow.set_experiment(train_cfg.mlflow_experiment)
    run_name = train_cfg.mlflow_run_name or f"ppo-{timestamp}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(cfg.model_dump())

        pbar = tqdm(
            total=train_cfg.episodes,
            initial=0,
            desc="Training",
            unit="ep",
            dynamic_ncols=True,
        )

        while completed_episodes < start_episode + train_cfg.episodes:
            # ----------------------------------------------------------------
            # 1. Collect rollout
            # ----------------------------------------------------------------
            # fill() stores transitions into per-env buffers so that returns
            # can be computed independently — episode boundaries from one env
            # never affect advantage estimates of another.
            newly_completed = collector.fill(net, opponent_net, agent_cfg.rollout_steps)
            completed_episodes += newly_completed

            # ---- Card: GAE ----
            # Bootstrap V_card(s_{T+1}) for each env, then compute GAE on each
            # env's card buffer before merging into one combined card buffer.
            last_card_vals = collector.last_card_values(net)
            for env_buf, lv in zip(collector.per_env_card_rollouts, last_card_vals):
                env_buf.compute_gae(lv, agent_cfg.gamma, agent_cfg.gae_lambda)

            card_rollout.clear()
            card_rollout.merge_from(collector.per_env_card_rollouts)

            # ---- Trump: Monte-Carlo ----
            # Trump rewards are already patched with score_diff/157 at episode end.
            # Compute advantage = reward - V_trump(s) independently per env.
            for env_buf in collector.per_env_trump_rollouts:
                if len(env_buf) > 0:
                    env_buf.compute_advantages()

            trump_rollout.clear()
            non_empty_trump = [
                b for b in collector.per_env_trump_rollouts if len(b) > 0
            ]
            if non_empty_trump:
                trump_rollout.merge_from(non_empty_trump)

            # ----------------------------------------------------------------
            # 2. PPO update — n_epochs passes over the same rollout data
            # ----------------------------------------------------------------
            net.train()
            clip_eps = agent_cfg.clip_epsilon

            for _ in range(agent_cfg.n_epochs):
                # ---- Card update ----
                # Each phase uses a different network head (trump vs card),
                # so we group samples by phase, stack them, and forward through
                # the correct head in one batch per phase.
                for batch in card_rollout.mini_batches(agent_cfg.mini_batch_size):
                    obs_list: list = batch["obs"]
                    critic_obs_list: list = batch["critic_obs"]
                    masks_list: list = batch["masks"]
                    phases_b: list[Phase] = batch["phases"]

                    actions_b = batch["actions"].to(device)
                    old_lp_b = batch["log_probs"].to(device)
                    adv_b = batch["advantages"].to(device)
                    returns_b = batch["returns"].to(device)

                    B = len(actions_b)
                    new_lp = torch.zeros(B, device=device)
                    entropy = torch.zeros(B, device=device)
                    value = torch.zeros(B, device=device)

                    ph_idx = [k for k, p in enumerate(phases_b) if p == Phase.CARD]
                    if not ph_idx:
                        continue
                    ph_mask = torch.tensor(ph_idx, dtype=torch.long, device=device)
                    obs_ph = torch.stack([obs_list[k] for k in ph_idx]).to(device)
                    critic_obs_ph = torch.stack(
                        [critic_obs_list[k] for k in ph_idx]
                    ).to(device)
                    masks_ph = torch.stack([masks_list[k] for k in ph_idx]).to(
                        device
                    )

                    lp, ent, val = net.evaluate_actions(
                        obs_ph,
                        Phase.CARD,
                        masks_ph,
                        actions_b[ph_mask],
                        critic_obs_ph,
                    )
                    new_lp[ph_mask] = lp
                    entropy[ph_mask] = ent
                    value[ph_mask] = val

                    # ── PPO clipped surrogate objective ──────────────────────
                    # ratio = π_new(a|s) / π_old(a|s)  (computed in log-space for stability)
                    ratio = (new_lp - old_lp_b).exp()
                    surr1 = ratio * adv_b
                    # Clip ratio to [1-ε, 1+ε] to prevent the policy from taking
                    # too large an update step in one iteration.
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    clipped = torch.min(surr1, surr2)

                    # We are doing gradient ascent on the clipped objective, so we minimise the negative.
                    policy_loss = -clipped.mean()
                    value_loss = F.mse_loss(value, returns_b)
                    # Entropy bonus discourages premature policy collapse —
                    # keeps the agent exploring instead of locking onto one action.
                    # We return -entropy because PyTorch's Categorical.entropy() is positive, but we want to maximise it.
                    entropy_loss = -entropy.mean()

                    loss = (
                        policy_loss
                        + agent_cfg.value_coef * value_loss
                        + agent_cfg.entropy_coef * entropy_loss
                    )

                    optimizer_actor.zero_grad()
                    optimizer_critic.zero_grad()
                    loss.backward()
                    # Gradient clipping prevents a single bad batch from causing
                    # a catastrophically large parameter update.
                    nn.utils.clip_grad_norm_(net.parameters(), agent_cfg.max_grad_norm)
                    optimizer_actor.step()
                    optimizer_critic.step()

                    update_losses["policy/card"].append(policy_loss.item())
                    update_losses["value/card"].append(value_loss.item())
                    update_losses["entropy/card"].append(entropy_loss.item())

                # ---- Trump update ----
                # All trump transitions share the same head (trump_actor /
                # trump_critic), so we can stack observations directly without
                # grouping by phase.
                for batch in trump_rollout.mini_batches(agent_cfg.mini_batch_size):
                    obs_list = batch["obs"]
                    critic_obs_list = batch["critic_obs"]
                    masks_list = batch["masks"]
                    phases_b = batch["phases"]

                    actions_b = batch["actions"].to(device)
                    old_lp_b = batch["log_probs"].to(device)
                    adv_b = batch["advantages"].to(device)
                    returns_b = batch["returns"].to(device)

                    B = len(actions_b)
                    new_lp = torch.zeros(B, device=device)
                    entropy = torch.zeros(B, device=device)
                    value = torch.zeros(B, device=device)

                    # Trump has two sub-phases (TRUMP_0A and TRUMP_0B) but both
                    # use the same network heads — group them together.
                    for ph in (Phase.TRUMP_0A, Phase.TRUMP_0B):
                        ph_idx = [k for k, p in enumerate(phases_b) if p == ph]
                        if not ph_idx:
                            continue
                        ph_mask = torch.tensor(ph_idx, dtype=torch.long, device=device)
                        obs_ph = torch.stack([obs_list[k] for k in ph_idx]).to(device)
                        critic_obs_ph = torch.stack(
                            [critic_obs_list[k] for k in ph_idx]
                        ).to(device)
                        masks_ph = torch.stack([masks_list[k] for k in ph_idx]).to(
                            device
                        )

                        lp, ent, val = net.evaluate_actions(
                            obs_ph,
                            ph,
                            masks_ph,
                            actions_b[ph_mask],
                            critic_obs_ph,
                        )
                        new_lp[ph_mask] = lp
                        entropy[ph_mask] = ent
                        value[ph_mask] = val

                    ratio = (new_lp - old_lp_b).exp()
                    surr1 = ratio * adv_b
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    clipped = torch.min(surr1, surr2)

                    # Policy and entropy losses are negative because
                    # we want to maximise the clipped objective and entropy.
                    policy_loss = -clipped.mean()
                    value_loss = F.mse_loss(value, returns_b)
                    entropy_loss = -entropy.mean()

                    loss = (
                        policy_loss
                        + agent_cfg.value_coef * value_loss
                        + agent_cfg.entropy_coef * entropy_loss
                    )

                    optimizer_actor.zero_grad()
                    optimizer_critic.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), agent_cfg.max_grad_norm)
                    optimizer_actor.step()
                    optimizer_critic.step()

                    update_losses["policy/trump"].append(policy_loss.item())
                    update_losses["value/trump"].append(value_loss.item())
                    update_losses["entropy/trump"].append(entropy_loss.item())

            # ---- Opponent pool update ----
            prev = completed_episodes - newly_completed
            # As we finish multiple episodes at once,
            # we may have cross opponent_update boundaries — add a snapshot for each one we cross.
            for ep in range(prev + 1, completed_episodes + 1):
                if ep % train_cfg.opponent_update == 0:
                    opponent_pool.append(net.snapshot())
                    opponent_net = random.choice(opponent_pool)

            pbar.update(newly_completed)
            pbar.set_postfix(
                {
                    k: f"{sum(v) / len(v):.4f}"
                    for k, v in sorted(update_losses.items())
                    if v
                },
                refresh=False,
            )

            # ---- MLflow logging ----
            # Same logic as before, as we may have completed multiple episodes at once,
            # we check if we crossed the log_interval boundary to log metrics.
            need_to_log = (completed_episodes // train_cfg.log_interval) > (
                (completed_episodes - newly_completed) // train_cfg.log_interval
            )
            if need_to_log:
                metrics = collector.episode_stats()
                for k, v in update_losses.items():
                    if v:
                        metrics[f"loss/{k}"] = sum(v) / len(v)
                if metrics:
                    mlflow.log_metrics(metrics, step=completed_episodes)
                collector.reset_stats()
                update_losses.clear()

            # ---- Checkpoint ----
            # Same logic as before, as we may have completed multiple episodes at once,
            # we check if we crossed the save_interval boundary to save checkpoints.
            need_to_save = (completed_episodes // train_cfg.save_interval) > (
                (completed_episodes - newly_completed) // train_cfg.save_interval
            )
            if need_to_save:
                path = ckpt_dir / f"ppo_ep{completed_episodes}.pt"
                torch.save(
                    {
                        "net": net.state_dict(),
                        "optimizer_actor": optimizer_actor.state_dict(),
                        "optimizer_critic": optimizer_critic.state_dict(),
                        "episode": completed_episodes,
                        "config": cfg.model_dump(),
                    },
                    path,
                )
                tqdm.write(f"  → checkpoint saved: {path}")

        pbar.close()

    tqdm.write("Training complete.")
