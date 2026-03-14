
from dataclasses import dataclass

import torch
from jass.constant import Phase

@dataclass
class Transition:
    """
    A single (s, a, r, s', done) tuple plus the metadata needed for PER.

    Fields:
        obs        : Observation at time t.
        action     : Integer action taken.
        reward     : Scalar reward received (may be updated retroactively for trump).
        next_obs   : Observation at time t+1.
        done       : True if the episode terminated after this transition.
        phase      : "trump_0a" | "trump_0b" | "card" — selects the correct head.
        priority   : |TD-error|^alpha + eps; updated after each gradient step.
    """
    obs: torch.Tensor
    action: int
    reward: float
    next_obs: torch.Tensor
    done: bool
    phase: Phase
    priority: float = 1.0   # initialised high so new transitions are sampled soon


class SumTree:
    """
    Binary sum-tree that supports O(log N) priority updates and O(log N)
    weighted sampling.

    The idea of the SumTree is to store the priorities in a binary tree structure. 
    When one need to sample a transition, the transition will be sampled proportional to its priority.

    By setting the priorities in a binary tree structure, we can efficiently update the priorities and sample transitions in logarithmic time.
    The paradigm also changes. We take a value in the range [0, total) and traverse the tree to find the corresponding transition. 
    |--trans0(3)--|------trans1(6)------|----trans2(5)----|------trans3(6)------|...
    0             3                     9                 14                    20
    
    Finding where the value e.g. 13 falls in the tree will select the transition 2 with priority 5. 

    As we sample the value uniformly, we are guaranteed to sample transitions in proportion to their priority.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        # Full binary tree: `capacity` leaves → 2*capacity nodes total.
        # Leaves occupy indices [capacity, 2*capacity).
        # Tree indices between 0 and capacity-1 contains the sum of the subtree below.
        self.tree = [0.0] * (2 * capacity)
        # Data array to store the actual transitions, indexed by leaf position.
        self.data: list[Transition | None] = [None] * capacity
        self._write = 0 # next leaf to overwrite (circular)
        self._size = 0 # number of valid entries

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _propagate(self, leaf_idx: int, delta: float):
        """Propagate a priority change from leaf up to the root."""
        node = leaf_idx
        # We use 1-indexed heap so that the computation of the child becomes simpler:
        # left = 2 * node, right = 2 * node + 1
        while node > 1:
            parent = node // 2
            self.tree[parent] += delta
            node = parent

    def _leaf_index(self, pos: int) -> int:
        """Convert a data-array position to a tree-node index."""
        return pos + self.capacity

    @property
    def total(self) -> float:
        """Sum of all priorities — stored at the root (index 1)."""
        # We use 1-indexed heap so that the computation of the child becomes simpler:
        # left = 2 * node, right = 2 * node + 1
        return self.tree[1]

    @property
    def size(self) -> int:
        """Return the actual size of the tree."""
        return self._size
    
    def priority(self, idx: int) -> float:
        """Return the priority of the transition at data-array position `idx`."""
        return self.tree[self._leaf_index(idx)]

    def add(self, transition: Transition):
        """Insert a new transition, overwriting the oldest entry if full."""
        pos = self._write
        leaf = self._leaf_index(pos)

        # Update the tree with the new priority
        old = self.tree[leaf]
        # Propagate the change in priority up the tree
        self.tree[leaf] = transition.priority
        self._propagate(leaf, transition.priority - old)

        # Update the pointers for next write
        self.data[pos] = transition
        self._write = (self._write + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def update(self, pos: int, new_priority: float):
        """Update the priority of the transition at data-array position `pos`."""
        leaf  = self._leaf_index(pos)
        delta = new_priority - self.tree[leaf]
        self.tree[leaf] = new_priority
        self._propagate(leaf, delta)
        if self.data[pos] is not None:
            self.data[pos].priority = new_priority

    def sample_one(self, value: float) -> tuple[int, "Transition"]:
        """
        Find the leaf whose cumulative priority sum first exceeds `value`.

        Args:
            value : A sample drawn uniformly from [0, total).

        Returns:
            (pos, transition) where pos is the data-array index.
        """
        node = 1  # start at root
        while node < self.capacity:
            left = 2 * node
            if value <= self.tree[left]:
                # if the value is in the left subtree, go left
                node = left
            else:
                # if the value is in the right subtree, go right and subtract the left sum
                value -= self.tree[left]
                node = left + 1
        pos = node - self.capacity
        return pos, self.data[pos]

