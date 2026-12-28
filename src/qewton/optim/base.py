from collections.abc import Collection
from enum import Enum


class EvaluationPhase(Enum):
    """What a run of a graph is for. A run is in one phase; it decides
    which data the data nodes provide and how nodes behave that differ in
    training (e.g. a batch normalization).

    TRAIN
        Training, on the training data.
    TEST
        Testing, on the test data.
    VALIDATION
        Validating, on the validation data.
    PREDICT
        Evaluating the graph without a part in the training, on all data
        in its own order; the phase of a run that names none.
    """

    TRAIN = 0
    TEST = 1
    VALIDATION = 2
    PREDICT = 3


#: Every phase, for what names the phases it counts in (e.g. a constraint).
ALWAYS: tuple[EvaluationPhase, ...] = tuple(EvaluationPhase)


def phases_of(phases: EvaluationPhase | Collection[EvaluationPhase]) -> tuple[EvaluationPhase, ...]:
    """The phases named by one or several, each once in the order of
    `EvaluationPhase`."""
    named = (phases,) if isinstance(phases, EvaluationPhase) else phases
    return tuple(phase for phase in EvaluationPhase if phase in named)
