# -----------------------------------------------------------------------------
# Author: Camilo Chacón Sartori
# Date: 17-10-2024
#
# This file is part of OptiPattern.
#
# Copyright (c) [2024] Camilo Chacón Sartori

import time
from pathlib import Path

def generatename(prefix, extension):
    return f"{prefix}.{extension}"


def write_file(content, prefix, filename):
    path = Path(f"outputs/{prefix}/")
    path.mkdir(parents=True, exist_ok=True)

    with open(path / filename, "w") as f:
        f.write(content)
        print(f"{prefix} generated: {path / filename}")
