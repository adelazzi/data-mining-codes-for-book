"""Shared helpers for the tests.

The chapter folders have dashes in their names (ch05-knn), so they cannot be imported
as packages; load("ch05-knn/knn.py") imports one file as a module instead.
"""
import importlib.util
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")          # never open a window during tests
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(relative_path):
    path = os.path.join(ROOT, relative_path)
    sys.path.insert(0, os.path.dirname(path))       # so "from pam import PAM" works
    name = relative_path.replace("/", "_").replace("-", "_")[:-3]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
