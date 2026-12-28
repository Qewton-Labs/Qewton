from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("qewton")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "unknown"

from .algorithms import *
from .algorithms import building_blocks as bb
from .config import *
from .data import *

from .graphs import *
from .graphs.pipelines import *
from .optim.parameters import *
from . import optim
from .optim.base import ALWAYS, EvaluationPhase
from .constraints import *

from . import visualization as viz

from . import geometries
from . import backends
