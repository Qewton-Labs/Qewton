from typing import Any

from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.tuner.base import Tuner


class RandomSearchTuner(Tuner):

    def _get_trial_parameters(self) -> list[dict[HyperParameter, Any]]:
        return self.hp_dag.create_random_samples(self.trial_number)
