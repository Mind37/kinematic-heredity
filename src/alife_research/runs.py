"""Run folders under `runs/`: the config, a log, every session's device, and a resumable checkpoint.

A run can stop and resume on a different machine (say, start on the Mac and finish on a GPU VM): copy the folder
across and pass it to `--resume`.
"""

import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from alife_research.config import RunConfig

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Run:
    def __init__(self, root: Path, config: RunConfig):
        self.root = root
        self.config = config

    @classmethod
    def create(cls, config: RunConfig, runs_dir: Path = RUNS_DIR) -> "Run":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        root = runs_dir / f"{config.name}-{config.profile}-{stamp}"
        root.mkdir(parents=True)
        (root / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
        return cls(root, config)

    @classmethod
    def resume(cls, root: str | Path) -> "Run":
        root = Path(root)
        return cls(root, RunConfig.from_dict(json.loads((root / "config.json").read_text())))

    def start_session(self, device_description: str) -> None:
        """Records which machine and device this stretch of the run used."""
        path = self.root / "sessions.json"
        sessions = json.loads(path.read_text()) if path.exists() else []
        sessions.append({"started": _now(), "host": socket.gethostname(), "device": device_description})
        path.write_text(json.dumps(sessions, indent=2))
        self.log(f"session on {socket.gethostname()}, {device_description}")

    def log(self, message: str) -> None:
        line = f"{_now()} {message}"
        print(line)
        with open(self.root / "run.log", "a") as f:
            f.write(line + "\n")

    def save_checkpoint(self, step: int, arrays: dict[str, np.ndarray], extra: dict[str, Any] | None = None) -> None:
        """Writes the checkpoint to a temporary file first, so an interrupted save never corrupts the last one."""
        tmp = self.root / "checkpoint.tmp.npz"
        np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
        os.replace(tmp, self.root / "checkpoint.npz")
        (self.root / "checkpoint.json").write_text(json.dumps({"step": step, "saved": _now(), **(extra or {})}))

    def load_checkpoint(self) -> tuple[int, dict[str, np.ndarray], dict[str, Any]] | None:
        if not (self.root / "checkpoint.npz").exists():
            return None
        info = json.loads((self.root / "checkpoint.json").read_text())
        with np.load(self.root / "checkpoint.npz") as data:
            arrays = {k: data[k] for k in data.files}
        info.pop("saved", None)
        return info.pop("step"), arrays, info
