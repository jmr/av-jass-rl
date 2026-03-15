import random
import torch
from jass.buffers.types import Transition, SumTree
from jass.buffers.base import ReplayBuffer


class PERBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer backed by a sum-tree.
    Args:
        capacity  : Maximum number of transitions stored (oldest overwritten).
        alpha     : Priority exponent. 0 = uniform, 1 = fully prioritised.
        beta_start: Initial IS exponent. Annealed to 1.0 over `beta_steps`.
        beta_steps: Number of sample() calls over which β reaches 1.0.
        eps       : Small constant added to priorities to ensure every
                    transition has non-zero probability of being sampled.
    """

    def __init__(
        self,
        capacity: int,
        alpha: float,
        beta_start: float,
        beta_steps: int,
        eps: float,
    ):
        super().__init__(capacity)
        self.alpha = alpha
        self.eps = eps
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self._n_sampled = 0  # counts sample() calls for β annealing

        self._tree = SumTree(capacity)

    def __len__(self) -> int:
        return self._tree.size

    @property
    def position_to_write(self) -> int:
        """Return the next position to write a new transition."""
        return self._tree._write

    @property
    def beta(self) -> float:
        """Current IS exponent, linearly annealed from beta_start to 1.0."""
        # Linearly scale the beta from beta_start to 1.0 over beta_steps sample() calls.
        fraction = min(1.0, self._n_sampled / self.beta_steps)
        return self.beta_start + fraction * (1.0 - self.beta_start)

    def add(
        self,
        obs: torch.Tensor,
        action: int,
        reward: float,
        next_obs: torch.Tensor,
        done: bool,
        phase: str,
    ):
        """
        Store a new transition.

        New transitions receive the maximum current priority so they are
        guaranteed to be sampled at least once before their TD-error is known.
        This is standard PER practice; it avoids new transitions being starved
        out by high-priority old ones.
        """
        t = Transition(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            phase=phase,
            priority=self.max_priority,
        )
        self._tree.add(t)

    def update_reward(self, pos: int, reward: float):
        """
        Overwrite the stored reward for the transition at position `pos`.

        Used for retroactive trump reward assignment: after an episode ends,
        the trump buffer entry's reward is set to r_final before the next
        sampling call. This is necessary because the quality of a trump choice
        only becomes apparent at game end.
        """
        if self._tree.data[pos] is not None:
            self._tree.data[pos].reward = reward

    def update_priority(self, pos: int, td_error: float):
        """
        Recompute and store the priority for transition at `pos` after a
        gradient step.

        Args:
            pos      : Data-array index returned by sample().
            td_error : |y - Q(s,a)| for that transition.
        """
        priority = (abs(td_error) + self.eps) ** self.alpha
        self._tree.update(pos, priority)
        if priority > self.max_priority:
            self.max_priority = priority

    def sample(
        self, batch_size: int
    ) -> tuple[list["Transition"], list[int], torch.Tensor]:
        """
        Sample a batch of transitions proportional to their priorities.

        Returns:
            transitions : List of sampled Transition objects.
            indices     : Data-array positions (needed for priority updates).
            weights     : IS weights as a tensor, normalised to [0, 1].
                          Multiply the TD loss by these before backprop.
        """
        assert len(self) >= batch_size, (
            f"Buffer has {len(self)} transitions, need at least {batch_size}"
        )

        self._n_sampled += 1
        beta = self.beta
        total = self._tree.total
        # Get the length of a single segment; we will sample one value from each segment.
        segment = total / batch_size

        transitions, indices, priorities = [], [], []
        for i in range(batch_size):
            # Sample a value uniformly from the i-th segment.
            value = random.uniform(segment * i, segment * (i + 1))
            # get the corresponding transition and its priority
            pos, transition = self._tree.sample_one(value)
            transitions.append(transition)
            indices.append(pos)
            prob_transition = self._tree.priority(pos) / total
            priorities.append(prob_transition)

        # IS weights: w_i = (1 / (N * P(i)))^β, normalised by max(w_j)
        # as described in the paper
        # Because we sample non-uniformly, we introduce a bias
        # high-priority transitions are over-represented. The IS weight corrects this:
        # low-probability transition get higher weights, high-probability transitions get lower weights.
        # as we are dividing by the probability of sampling the transition, we are correcting for the bias introduced by non-uniform sampling.
        n = len(self)
        weights = (1.0 / (n * torch.tensor(priorities, dtype=torch.float32))) ** beta
        weights = weights / weights.max()  # normalise to [0, 1]

        return transitions, indices, weights
