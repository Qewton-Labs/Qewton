from pathlib import Path
from typing import Any

from qewton.config.saving.saving import Serializable, Serializer
from qewton.config.saving.loading import Deserializer
from qewton.config.saving.schema_keys import SavingKeys


class SavedValue(Serializable):
    """The root of a save whose value is not Serializable itself, e.g. a
    dict or a list of objects: it is saved as any attribute is, and
    :func:`load` gives the value back.

    Args:
        value: The value.
    """

    def __init__(self, value: Any) -> None:
        self.value = value


def save(
    obj: Any, path: str | Path, replace: bool = False, compress=False, placements: bool = False
) -> None:
    """Saves a Serializable object, or a value of them such as a dict or a
    list (objects shared between its items stay shared), to the specified
    path.

    Args:
        obj (Serializable | Any): The object or value to be saved.
        path (str | Path): The path where the object will be saved.
        replace (bool, optional): If True, replaces existing files. Defaults to False.
        compress (bool, optional): If True, compresses the saved files. Defaults to False.
        placements (bool, optional): If True, the file also holds where each
            node is placed (`Node.placement`), for :func:`load` to place it
            there again. Defaults to False.
    """
    serializer = Serializer(path, replace=replace, compress=compress, placements=placements)
    root = obj if isinstance(obj, Serializable) else SavedValue(obj)
    root.save(serializer)
    serializer.save()


def load(path: str | Path, placements: bool = False) -> Any:
    """Loads a Serializable object from the specified path. Its data lies on
    the CPU, whatever machine it was saved on, unless `placements` is given.

    Args:
        path (str | Path): The path from which the object will be loaded.
        placements (bool, optional): If True, every node is placed where it
            was when it was saved. Defaults to False.

    Returns:
        Serializable | Any: The loaded object or value.

    Raises:
        ValueError: If `placements` is True and the file holds none, or a
            node cannot be placed there on this machine.
    """
    deserializer = Deserializer(path)
    deserializer.load()
    if placements:
        if not deserializer.config_data.get(SavingKeys.KEY_PLACEMENTS, False):
            raise ValueError(f"{path} was saved without placements; save it with `placements=True`.")
        _place(deserializer)
    root = deserializer.id_to_obj[0]  # The root object has ID 0
    return root.value if isinstance(root, SavedValue) else root


def _place(deserializer: Deserializer) -> None:
    """Place the loaded nodes where they were; a GraphNode moves the nodes
    inside it, so it comes before them."""
    from qewton.graphs.control_nodes.graph_node import nodes_inside  # imported late: graphs import config
    from qewton.graphs.nodes import Node

    nodes = [obj for obj in deserializer.id_to_obj.values() if isinstance(obj, Node)]
    for node in nodes_inside(nodes):
        if node in deserializer.placements:
            node.to(deserializer.placements[node])
