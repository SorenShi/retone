"""Per-trial log: one compressed npz with 50 Hz arrays + one JSON with the configuration and the outcome."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np


class TrialLog:
    def __init__(self, directory: Path | None, name: str):
        self.dir = Path(directory) if directory is not None else None      # None: keep in memory only (batch sweeps)
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.rows: dict[str, list] = {}
        self.meta: dict = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
                           "platform": platform.platform()}

    def add(self, **fields) -> None:
        for key, value in fields.items():
            self.rows.setdefault(key, []).append(np.asarray(value))

    @property
    def n(self) -> int:
        return len(next(iter(self.rows.values()))) if self.rows else 0

    def save(self, outcome: dict) -> Path | None:
        self.meta["outcome"] = outcome
        if self.dir is None:
            return None
        from retone_deploy.interrupts import deferred
        with deferred():                       # a Ctrl-C now must not leave half a log
            return self._write()

    def _write(self) -> Path:
        arrays = {}
        for key, values in self.rows.items():
            try:
                arr = np.stack(values)
            except ValueError:
                continue
            arrays[key] = arr.astype(np.float32) if arr.dtype == np.float64 else arr
        npz = self.dir / f"{self.name}.npz"
        tmp = self.dir / f"{self.name}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, npz)
        meta_tmp = self.dir / f"{self.name}.tmp.json"
        meta_tmp.write_text(json.dumps(self.meta, indent=2, default=_jsonable) + "\n")
        os.replace(meta_tmp, self.dir / f"{self.name}.json")
        return npz


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)
