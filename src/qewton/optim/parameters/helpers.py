from enum import Enum
from functools import partial


class HyperParameterState(Enum):
    """Denotes the state of a HyperParameter and how it is handled in the
    tuning process.

    FIXED
        The Hyperparameter does not change and is ignored while tuning.
    OPTIMIZE
        The Hyperparameter is changed in the tuning process.
    INFERRED
        The Hyperparameter is open until matching the configurations of a
        graph infers it from the connected data; ignored while tuning.
    """

    FIXED = 1
    OPTIMIZE = 2
    INFERRED = 3


class HyperParameterScale(Enum):
    """Influence the sampling of HyperParameters.

    LINEAR
        A uniform sampling in the given parameter range.
    LOG
        A uniform logarithmic sampling in the given parameter range.
    POWER
        Sampling via a power law x**power, where power can be set in the
        HyperParameter class. power > 1 leads to a bias toward lower values,
        p < 1 leads to a bias toward higher values.
    """

    LINEAR = "linear"
    LOG = "log"
    POWER = "power"


class HyperParameterCondition:
    """A condition that describes when HyperParameters should be active.

    Args:
        func (Callable) : The function obtains the values of a trial, a
            dictionary from HyperParameters to values (None for the current
            values), and returns true if some condition is fulfilled. The
            processes of a tuning get it pickled, so it is no lambda there.
        deps (set[HyperParameter]) : All HyperParameters that this condition
            depends on.
    """

    def __init__(self, func, deps: set):
        self.func = func
        self.deps = deps

    def evaluate(self, config: dict) -> bool:
        """Evaluates the condition.

        Args:
            config (dict) : The values of a trial by HyperParameter; without
                the value of one it depends on, the condition does not hold.
        """
        if config is not None:
            if any(source not in config for dep in self.deps for source in dep.sources):
                return False
        return self.func(config)

    def __and__(self, other):
        return _HyperParameterConditionCombination(
            partial(_all_hold, self, other), self.deps.union(other.deps)
        )

    def __or__(self, other):
        return _HyperParameterConditionCombination(
            partial(_any_holds, self, other), self.deps.union(other.deps)
        )

    def __invert__(self):
        return _HyperParameterConditionCombination(partial(_holds_not, self), deps=self.deps)

    def __bool__(self):
        raise RuntimeError(
            "Condition objects cannot be used with 'if' or 'not'. "
            "Use .evaluate() explicitly."
        )


class _HyperParameterConditionCombination(HyperParameterCondition):
    """Helper class to have a more efficient evaluate function."""

    def evaluate(self, config) -> bool:
        return self.func(config)


# Functions of the module, not lambdas: they can be pickled, and a copied
# condition holds the copies of its hyperparameters.


def _all_hold(first: HyperParameterCondition, second: HyperParameterCondition, config) -> bool:
    return first.evaluate(config) and second.evaluate(config)


def _any_holds(first: HyperParameterCondition, second: HyperParameterCondition, config) -> bool:
    return first.evaluate(config) or second.evaluate(config)


def _holds_not(condition: HyperParameterCondition, config) -> bool:
    return not condition.evaluate(config)
