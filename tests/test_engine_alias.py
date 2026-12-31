"""The deprecated ``octopi.pytorch`` path must keep resolving to ``octopi.engine``."""
import importlib
import sys

import pytest


def test_old_path_is_the_same_module():
    for name in [m for m in sys.modules if m.startswith("octopi.pytorch")]:
        del sys.modules[name]

    with pytest.warns(DeprecationWarning, match="octopi.engine"):
        importlib.import_module("octopi.pytorch")

    from octopi.engine import train_helper as new
    from octopi.pytorch import train_helper as old
    import octopi.pytorch.train_helper as dotted

    assert old is new and dotted is new
    assert new.__name__ == "octopi.engine.train_helper"
    assert new.__spec__.name == "octopi.engine.train_helper"

    from octopi.pytorch.train_helper import auto_amp
    assert auto_amp is new.auto_amp


def test_unknown_submodule_still_fails():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("octopi.pytorch.does_not_exist")
