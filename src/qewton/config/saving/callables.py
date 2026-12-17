from pathlib import Path
from typing import Any

from qewton.config.saving.saving import Serializable, Serializer
from qewton.config.saving.loading import Deserializer


class SavedValue(Serializable):
    """The root of a save whose value is not Serializable itself, e.g. a
    dict or a list of objects: it is saved as any attribute is, and
    :func:`load` gives the value back.

    Args:
        value: The value.
    """

    def __init__(self, value: Any) -> None:
        self.value = value


def save(obj: Any, path: str | Path, replace: bool = False, compress=False) -> None:
    """Saves a Serializable object, or a value of them such as a dict or a
    list (objects shared between its items stay shared), to the specified
    path.

    Args:
        obj (Serializable | Any): The object or value to be saved.
        path (str | Path): The path where the object will be saved.
        replace (bool, optional): If True, replaces existing files. Defaults to False.
        compress (bool, optional): If True, compresses the saved files. Defaults to False.
    """
    serializer = Serializer(path, replace=replace, compress=compress)
    root = obj if isinstance(obj, Serializable) else SavedValue(obj)
    root.save(serializer)
    serializer.save()


def load(path: str | Path) -> Any:
    """Loads a Serializable object from the specified path.

    Args:
        path (str | Path): The path from which the object will be loaded.

    Returns:
        Serializable | Any: The loaded object or value.
    """
    deserializer = Deserializer(path)
    deserializer.load()
    root = deserializer.id_to_obj[0]  # The root object has ID 0
    return root.value if isinstance(root, SavedValue) else root
