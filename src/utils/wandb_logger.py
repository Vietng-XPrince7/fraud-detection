"""Safe Weights & Biases logger — never uploads large raw Parquet/CSV datasets."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class SafeWandbLogger:
    """Thin wrapper over wandb that degrades gracefully to no-op when disabled/unavailable."""

    def __init__(
        self,
        enabled: bool = False,
        project: str = "aml-graph-v2",
        run_name: str = "aml_v2_run",
        mode: str = "disabled",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.enabled = enabled and mode != "disabled"
        self._run = None
        if not self.enabled:
            return
        try:
            import wandb  # type: ignore

            self._run = wandb.init(
                project=project,
                name=run_name,
                mode=mode,
                config=config or {},
                reinit=True,
            )
            self._wandb = wandb
        except ImportError:
            logger.warning("[wandb] package not installed; continuing with no-op logger.")
            self.enabled = False
        except Exception as exc:
            logger.warning("[wandb] initialization failed (%s); continuing with no-op logger.", exc)
            self.enabled = False

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or self._run is None:
            return
        self._wandb.log(metrics, step=step)

    def log_table(self, key: str, rows: list[dict[str, Any]]) -> None:
        if not self.enabled or self._run is None or not rows:
            return
        cols = list(rows[0].keys())
        data = [[r.get(c) for c in cols] for r in rows]
        self._wandb.log({key: self._wandb.Table(columns=cols, data=data)})

    def finish(self) -> None:
        if self.enabled and self._run is not None:
            self._run.finish()
            self._run = None

