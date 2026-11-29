"""Test-only stand-ins for hardware / heavy ML modules so the app imports without a screen (CI, Linux)."""
import sys, types, importlib.abc, importlib.machinery
from unittest.mock import MagicMock

STUB_ROOTS = {"GPUtil", "dashscope", "pyautogui", "pynput", "qwen_vl_utils", "torch",
              "transformers", "Quartz", "uiautomation", "win10toast"}

class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        root = name.split(".")[0]
        if root in STUB_ROOTS or name.startswith("google.generativeai") or name == "google":
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None
    def create_module(self, spec):
        m = MagicMock(name=spec.name)
        m.__path__ = []; m.__spec__ = spec; m.__name__ = spec.name
        return m
    def exec_module(self, module):
        pass

def install():
    sys.meta_path.insert(0, _Finder())
    # screeninfo: real-looking monitor objects (Windows code path uses .x/.y/.width/.height/.name)
    si = types.ModuleType("screeninfo")
    class Monitor:
        def __init__(self, x=0, y=0, width=1920, height=1080, name="\\\\.\\DISPLAY1", is_primary=True):
            self.x, self.y, self.width, self.height, self.name, self.is_primary = x, y, width, height, name, is_primary
    si.Monitor = Monitor
    si.get_monitors = lambda: [Monitor()]
    sys.modules["screeninfo"] = si
