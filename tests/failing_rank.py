"""A callback that makes one rank of a placed training fail, for the tests
of failing ranks (`test_matrix_placed_training`). Kept apart from
`parallel_cases`, which imports no backend library at import time."""

import os
from enum import Enum

from qewton.optim.trainer.callbacks.base_callback import Callback


class Failure(Enum):
    """How the rank fails."""

    #: It raises; the other ranks wait in the collectives of the next step.
    RAISES = "raises"
    #: Its process ends without a result.
    CRASHES = "crashes"


class FailsOnRank(Callback):
    """Makes rank `rank` fail as `failure` at the end of its step `step`."""

    def __init__(self, failure: Failure, rank: int = 1, step: int = 2) -> None:
        super().__init__()
        self.failure, self.rank, self.step = failure, rank, step
        self.steps = 0

    def on_train_step_end(self, state) -> None:
        self.steps += 1
        if self.steps != self.step or state.backend.parallel.rank() != self.rank:
            return
        if self.failure is Failure.CRASHES:
            os._exit(3)
        raise ValueError(f"rank {self.rank} failed in step {self.step}")
