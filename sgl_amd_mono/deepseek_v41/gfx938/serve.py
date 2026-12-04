# SPDX-License-Identifier: Apache-2.0
"""Start SGLang on gfx938 with DTK FlyDSL as the process's MLIR runtime."""

import runpy
import sys
from pathlib import Path


def main():
    # The mixed-platform DTK image adds NVIDIA's separate MLIR bindings
    # through nvidia_cutlass_dsl_packages.pth. Loading both extension modules
    # aborts in nanobind before model construction. Spawned TP workers inherit
    # the parent's sys.path through multiprocessing.spawn.
    sys.path[:] = [
        path
        for path in sys.path
        if Path(path).parts[-2:] != ("nvidia_cutlass_dsl", "dsl_packages")
    ]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
