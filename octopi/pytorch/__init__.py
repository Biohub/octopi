"""
Deprecated alias for :mod:`octopi.engine`.

``octopi.pytorch`` was renamed to ``octopi.engine``. Old import paths such as
``from octopi.pytorch.inference import Predictor`` keep working for one release:
every ``octopi.pytorch.<name>`` resolves to the very same module object as
``octopi.engine.<name>``. This package will be removed in a future release.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_OLD, _NEW = __name__, "octopi.engine"

warnings.warn(
    f"'{_OLD}' has been renamed to '{_NEW}' and will be removed in a future "
    f"release; update your imports to '{_NEW}'.",
    DeprecationWarning,
    stacklevel=2,
)


class _EngineAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``octopi.pytorch.<name>`` to the ``octopi.engine.<name>`` module."""

    def __init__(self):
        self._specs = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_OLD + "."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(_NEW + spec.name[len(_OLD):])
        self._specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system stamps the alias spec onto the module it was handed;
        # put the real one back so the engine module is left untouched.
        for name in [n for n, s in self._specs.items() if s.name == module.__name__]:
            module.__spec__ = self._specs.pop(name)


if not any(isinstance(f, _EngineAlias) or type(f).__name__ == "_EngineAlias" for f in sys.meta_path):
    sys.meta_path.insert(0, _EngineAlias())
