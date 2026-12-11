# DEVICE CONTROLLER V0

# Text model sends the JSON, then this file validates it -> Then a registered tool is called

import difflib
import json
import os
import platform
import re
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

try:
    import psutil
except ImportError:
    psutil = None


# Backends

# This class is called when a command can't be carried than to return an error

class NotSupported(Exception):
    pass


class Backend:

    name = 'base'

    # Searches the command name then call the function id
    def __init__(self):
        self._apps: dict[str, str] | None = None

    def _discover_apps(self) -> dict[str, str]:
        raise NotSupported(f"Apps discovery on {self.name}")

    def _launch(self, launch_id: str) -> None:
        raise NotSupported(f"Launching Apps on {self.name}")

    def system_info(self) -> dict:
        raise NotSupported(f"System info on {self.name}")

    def scroll(self, direction: str, amount: int) -> str:
        raise  NotSupported(f"Scrollingon{self.name}")


    def apps(self, refresh=False) -> dict[str, str]:

        if self._apps is None or refresh:
            self._apps = self._discover_apps()
        return self._apps