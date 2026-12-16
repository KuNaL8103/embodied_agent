import importlib

import ament_index_python


def test_package_importable():
    module = importlib.import_module("embodied_task_planning")
    assert module.__version__ == "0.1.0"


def test_package_registered():
    prefix = ament_index_python.get_package_prefix("embodied_task_planning")
    assert prefix
