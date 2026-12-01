"""Weights & Biases logging (rank 0 only). Aggregate metrics and charts only: the challenge data is
confidential, so no audio, transcripts or per-utterance predictions are ever sent.

Mode: online when WANDB_API_KEY is available (env / Kaggle secret exported by the notebook); otherwise
offline into <run>/wandb, which is part of the downloaded output -> `wandb sync <run>/wandb/offline-run-*`.
The run id is derived from the run name, so continuation sessions append to the same W&B run.
"""
import hashlib
import logging
import os
from pathlib import Path


class Tracker:
    def __init__(self, cfg, run, fingerprint, git, extra_config=None, enabled=True):
        self.wandb = None
        tcfg = cfg.get("tracking") or {}
        if not enabled or not tcfg.get("wandb", False) or os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true"):
            return
        try:
            import wandb
        except ImportError:
            logging.warning("wandb not installed: W&B logging disabled (JSONL logs still written)")
            return
        mode = os.environ.get("WANDB_MODE") or ("online" if os.environ.get("WANDB_API_KEY") else "offline")
        name = tcfg["run_name"]
        run_id = name + "-" + hashlib.sha256((cfg["run_name"] + fingerprint["sha256"]).encode()).hexdigest()[:8]
        config = {"commit": (git or {}).get("commit"), "proposal": tcfg.get("proposal"), "round": tcfg.get("round"),
                  "location": tcfg.get("location"), "run_name_internal": cfg["run_name"],
                  "fingerprint": fingerprint["sha256"], "model": cfg["model"], "features": cfg["features"],
                  "training": cfg["training"], "data": cfg["data"], "evaluation": cfg["evaluation"],
                  **(extra_config or {})}
        directory = Path(run)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            self.run = wandb.init(project=tcfg["project"], entity=tcfg.get("entity") or None, name=name,
                                  id=run_id, resume="allow", tags=list(tcfg.get("tags", [])), config=config,
                                  dir=str(directory), mode=mode, settings=wandb.Settings(console="off"))
            self.wandb = wandb
            logging.info("W&B run %s (%s mode, id %s)", name, mode, run_id)
        except Exception as exc:  # tracking must never stop training
            logging.warning("W&B init failed (%s): continuing without W&B", type(exc).__name__)

    def log(self, data, step):
        if self.wandb is None:
            return
        try:
            self.wandb.log({k: v for k, v in data.items() if isinstance(v, (int, float)) and v is not None}, step=step)
        except Exception as exc:
            logging.warning("W&B log failed: %s", type(exc).__name__)

    def log_media(self, step, images=None, tables=None):
        if self.wandb is None:
            return
        try:
            payload = {}
            for key, path in (images or {}).items():
                if Path(path).is_file():
                    payload[key] = self.wandb.Image(str(path))
            for key, (columns, rows) in (tables or {}).items():
                payload[key] = self.wandb.Table(columns=columns, data=rows)
            if payload:
                self.wandb.log(payload, step=step)
        except Exception as exc:
            logging.warning("W&B media log failed: %s", type(exc).__name__)

    def summary(self, values):
        if self.wandb is None:
            return
        try:
            for k, v in values.items():
                self.run.summary[k] = v
        except Exception:
            pass

    def finish(self):
        if self.wandb is not None:
            try:
                self.wandb.finish()
            except Exception:
                pass
