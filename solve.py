#!/usr/bin/env python3
"""
MQ-Tensor-XL: INT8 Tensor Core Implicit Block-Wiedemann XL Solver over GF(31).
Clean top-level CLI entrypoint.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_mq_wiedemann_imma import main  # noqa: E402

if __name__ == "__main__":
    main()
