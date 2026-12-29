from collections.abc import Callable
from enum import Enum
import inspect
from typing import Any, Protocol, runtime_checkable
from pathlib import Path
import json
import gzip
import os
import logging
import shutil

from qewton.config.saving.schema_keys import SavingKeys
from qewton.config.saving.loading import Deserializer


class Serializer:
    """Handles the serialization of objects into a structured format
    for saving to disk.

    Args:
        path (str | Path): The path where the serialized data will be saved.
        replace (bool, optional): If True, replaces existing files.
            Defaults to False.
        compress (bool, optional): If True, compresses the saved files.
            Defaults to False.
        placements (bool, optional): If True, nodes write where they are
            placed. Defaults to False.
    """

    def __init__(self, path: str | Path, replace: bool = False, compress=False, placements: bool = False) -> None:
        self.placements = placements
        self.original_path = Path(path)
        if self.original_path.exists() and not replace:
            raise FileExistsError(f"The path {path} already exists. \
                    Use replace=True to allow to overwrite it.")

        self.path = Path(str(self.original_path) + "_temp")
        self.parameter_path = self.path / SavingKeys.FILE_PARAMETERS
        self.compress = compress
        # create the temporary directory for saving
        if not self.path.exists():
            os.makedirs(self.path)
        if not self.parameter_path.exists():
            os.makedirs(self.parameter_path)

        self.file_counter = 0
        self.id_dictionary = {}
        self._id_idx_mapping = {}
        # Every added object is kept alive while saving: objects are told
        # apart by their id, which Python reuses for new objects once an
        # object is freed (e.g. a temporary one made only to be saved).
        self._added: list = []

    def add_objects(self, parent_obj, objects: list) -> list[int]:
        """Adds a list of objects to the serialization dictionary,
        assigning each a unique index. The index depends on the internal
        python id and whether the object has already been added to the Serializer.

        Args:
            parent_obj (_type_): The original object that is adding the objects.
                This is used for error reporting and circumvent circular references.
            objects (list): All objects that should be added to the
                serialization dictionary.

        Raises:
            TypeError: If an object is not serializable, a TypeError is raised.

        Returns:
            list[int]: The list of indices corresponding to the added objects.
            Each index maps to the position of the object in the
            serialization dictionary.
        """
        index_mapping = []

        if id(parent_obj) not in self.id_dictionary:
            self._added.append(parent_obj)
            self.id_dictionary[id(parent_obj)] = parent_obj
            self._id_idx_mapping[id(parent_obj)] = len(self._id_idx_mapping)

        for obj in objects:
            obj_id = id(obj)
            # Object was already added, so we just append its index to the mapping
            if obj_id in self.id_dictionary:
                index_mapping.append(self._id_idx_mapping[obj_id])
                continue

            # Add the object to the dictionary and assign it an index
            self._added.append(obj)
            self.id_dictionary[obj_id] = obj
            self._id_idx_mapping[obj_id] = len(self._id_idx_mapping)
            index_mapping.append(self._id_idx_mapping[obj_id])

            if isinstance(obj, (float, int, str, bool, type(None))):
                continue  # Skip serialization for primitive types
            if obj is Ellipsis:
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_ELLIPSIS
                }
            if isinstance(obj, slice):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_SLICE,
                    SavingKeys.KEY_VALUES: [obj.start, obj.stop, obj.step],
                }
            if isinstance(obj, type):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_CLASS_OBJ,
                    SavingKeys.KEY_CLASS: obj.__name__,
                    SavingKeys.KEY_MODULE: obj.__module__,
                }
            elif isinstance(obj, Serializable):
                obj.save(self)  # Serialize the object using its save method
            elif isinstance(obj, list):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_LIST,
                    SavingKeys.KEY_VALUES: self.add_objects(obj, obj),
                }
            elif isinstance(obj, tuple):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_TUPLE,
                    SavingKeys.KEY_VALUES: self.add_objects(obj, list(obj)),
                }
            elif isinstance(obj, set):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_SET,
                    SavingKeys.KEY_VALUES: self.add_objects(obj, list(obj)),
                }
            elif isinstance(obj, dict):
                serialize_dict = {}
                for key, value in obj.items():
                    k_serialized = self.add_objects(obj, [key])[0]
                    v_serialized = self.add_objects(obj, [value])[0]
                    serialize_dict[k_serialized] = v_serialized
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_DICT,
                    SavingKeys.KEY_VALUES: serialize_dict,
                }
            elif isinstance(obj, Enum):
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_ENUM,
                    SavingKeys.KEY_CLASS: obj.__class__.__name__,
                    SavingKeys.KEY_MODULE: obj.__class__.__module__,
                    SavingKeys.KEY_VALUES: obj.value,
                }
            elif (backend := _backend_of(obj)) is not None:
                # a tensor of a backend: saved by it in a parameter file
                param_extension = f"parameter_{self.file_counter}"
                param_path = self.parameter_path / param_extension
                self.file_counter += 1
                backend.save_data(obj, path=param_path)  # type: ignore
                self.id_dictionary[obj_id] = {
                    SavingKeys.KEY_TYPE: SavingKeys.KEY_BACKEND_PARAMETER,
                    SavingKeys.KEY_CLASS: _backend_name(backend),
                    SavingKeys.KEY_VALUES: param_extension,
                }

            # No case above serialized the object: it is still in the
            # dictionary as itself.
            if self.id_dictionary[obj_id] is obj:
                raise TypeError(
                    f"Object of type {type(obj)} is not serializable. "
                    f"This object belongs to {type(parent_obj)}."
                )

        return index_mapping

    def set_serialization_data(self, obj_id: int, data: dict) -> None:
        self.id_dictionary[obj_id] = data

    def save(self) -> None:
        """Saves all data stored in the Serializer to disk. It writes
        the serialized data to a JSON file, or compresses it if specified.
        It also saves general configuration data to a separate JSON file.
        """
        logger = logging.getLogger(__name__)
        logger.info("Saving to %s", self.path)

        # Save all the serialized data to a JSON file in the temporary directory
        saving_dict = {}
        for k, v in self.id_dictionary.items():
            saving_dict[self._id_idx_mapping[k]] = v

        # Build the text before opening the file, so a failing dump does not
        # leave an empty data file behind.
        data_text = json.dumps(saving_dict, indent=4)
        if self.compress:
            with gzip.open(self.path / SavingKeys.FILE_DATA, "wt", encoding="utf-8") as f:
                f.write(data_text)
        else:
            with open(self.path / SavingKeys.FILE_DATA, "w", encoding="utf-8") as f:
                f.write(data_text)

        # Save some general configuration data to a separate JSON file in the
        # temporary directory
        config_data = {
            SavingKeys.KEY_VERSION: SavingKeys.VERSION,
            SavingKeys.KEY_COMPRESSED: self.compress,
            SavingKeys.KEY_PLACEMENTS: self.placements,
        }
        with open(self.path / SavingKeys.FILE_CONFIG, "w", encoding="utf-8") as f:
            f.write(json.dumps(config_data, indent=4))

        # Move the temporary directory to the original path,
        # replacing it if it exists
        if Path(self.original_path).exists():
            shutil.rmtree(self.original_path)
        # rename the temporary save directory to the original path
        os.rename(self.path, self.original_path)

        logger.info("Saving completed")


class Transient:
    """An attribute of a `Serializable` that is not saved: where and how a
    run computes (e.g. a device) or what a run leaves behind (e.g. a cache,
    the mode of the run). Saved is what an object is and what a training
    has reached.

    Declared as a class attribute, `point_cache = Transient(None)`. An
    object that has not set the attribute, e.g. a loaded one, has its
    default; `factory` makes a default of its own for every object (e.g.
    `dict`).

    Args:
        default: The value of an object that has not set the attribute.
        factory: Makes that value for every object instead.
    """

    def __init__(self, default: Any = None, factory: Callable[[], Any] | None = None):
        self._default = default
        self._factory = factory
        self._name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        if obj is None:
            return self
        try:
            return obj.__dict__[self._name]
        except KeyError:
            value = self._default if self._factory is None else self._factory()
            obj.__dict__[self._name] = value
            return value

    def __set__(self, obj: Any, value: Any) -> None:
        obj.__dict__[self._name] = value


def is_transient(cls: type, name: str) -> bool:
    """Whether `cls` declares its attribute `name` as `Transient`."""
    return isinstance(inspect.getattr_static(cls, name, None), Transient)


def persistent_state(obj: Any) -> dict:
    """The attributes of `obj` that are saved: all but those its class
    declares `Transient`."""
    return {key: value for key, value in obj.__dict__.items() if not is_transient(type(obj), key)}


@runtime_checkable
class Serializable(Protocol):
    """A protocol that defines the interface for serializable objects.
    Any class that implements this protocol should provide methods
    for saving and loading its state.
    By default, it collects all attributes in the object's __dict__
    for serialization, except those its class declares `Transient`.
    """

    def _collect_serializable_attributes(self) -> tuple[list, list]:
        """
        Collects all attributes of the object that should be serialized.
        By default, all attributes in the object's __dict__ but the
        `Transient` ones.
        """
        state = persistent_state(self)
        return list(state), list(state.values())

    def save(self, serializer: Serializer) -> None:
        """The save method is responsible for serializing the object's state.
        It collects the object's attributes and adds them to the serializer.

        Args:
            serializer (Serializer): The serializer instance that manages the
                serialization process.
        """
        self_keys, self_args = self._collect_serializable_attributes()
        idx_mapping = serializer.add_objects(self, self_args)
        # TODO: Build one big dictionary with class names for qewton
        # modules, so file changes dont break saving?
        node_config = {
            SavingKeys.KEY_TYPE: SavingKeys.KEY_SERIALIZABLE,
            SavingKeys.KEY_CLASS: self.__class__.__name__,
            SavingKeys.KEY_MODULE: self.__class__.__module__,
            SavingKeys.KEY_SELF_ARGS: dict(zip(self_keys, idx_mapping)),
        }
        serializer.set_serialization_data(id(self), node_config)

    @classmethod
    def construct_new_object(cls, serializer: Deserializer, data_config: dict) -> Any:
        """Generates a new instance of the class without calling its
        __init__ method.

        Args:
            serializer (Deserializer): The deserializer instance that manages
                the loading process.
            data_config (dict): A dictionary containing the serialized data
                for the object.

        Returns:
            Any: A new instance of the class, without calling its __init__ method.
                The attributes will be set later.
        """
        return cls.__new__(cls)  # Create a new instance without calling __init__

    def ready_to_load(self, serializer: Deserializer, data_config: dict) -> bool:
        """Checks if all dependencies of the object are ready to be loaded.

        Args:
            serializer (Deserializer): The deserializer instance that manages
                the loading process.
            data_config (dict): A dictionary containing the serialized data
                for the object.

        Returns:
            bool: If the object is ready to be loaded (i.e., all its
                dependencies are ready).
        """

        if SavingKeys.KEY_SELF_ARGS not in data_config:
            return True  # No attributes to set, so it's ready to load
        return all(
            serializer.ready_to_reference.get(v_id, False)
            for v_id in data_config[SavingKeys.KEY_SELF_ARGS].values()
        )

    def upgrade(self, version: int) -> None:
        """Bring this object, loaded from a file of the older format
        `version`, up to date with its class. Called after every object of
        the file is loaded. Does nothing by default.

        Args:
            version: The format version of the file.
        """

    def load(self, serializer: Deserializer, data_config: dict) -> None:
        """Loads the object's state from the serialized data.
        It sets the object's attributes based on the serialized data.

        Args:
            serializer (Deserializer): The deserializer instance that manages
                the loading process.
            data_config (dict): A dictionary containing the serialized data
                for the object.
        """
        if SavingKeys.KEY_SELF_ARGS not in data_config:
            return  # No attributes to set

        for k, v in data_config[SavingKeys.KEY_SELF_ARGS].items():
            if not is_transient(type(self), k):  # files saved before it was declared
                setattr(self, k, serializer.id_to_obj[v])


def _backend_of(obj: Any):
    from qewton.backends import backend_of  # imported late: backends import config

    return backend_of(obj)


def _backend_name(backend) -> str:
    from qewton.backends import name_of

    return name_of(backend)
