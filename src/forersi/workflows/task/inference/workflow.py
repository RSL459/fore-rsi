# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `task-inference` workflow delivering bespoke inference code for a fixed target tuple.

`TaskInferenceWorkflow` specializes `TaskDefaultWorkflow` around one core thesis:
given one model architecture, one accelerator chip, and one specific cluster and workload state,
strip away general-purpose engine overhead and synthesize one cohesive, verified, customized
inference implementation.
"""

from pathlib import Path
from typing import ClassVar

from forersi.config import WorkflowConfig
from forersi.workflows.task.default import (
    KNOWLEDGE_BASE_DIR as DEFAULT_KNOWLEDGE_BASE_DIR,
)
from forersi.workflows.task.default import (
    PROMPTS_DIR as DEFAULT_PROMPTS_DIR,
)
from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR

__all__ = ["TaskInferenceWorkflow"]


class TaskInferenceWorkflow(TaskDefaultWorkflow):
    """Specialize the task execution loop for bespoke `(model x chip x cluster state)` inference code.

    Specialization architecture:
        Coordinator      --> lock fixed model/dtype, chip & deployment budget, and live cluster/workload
                             targets into versioned `TaskSubmission`s
        Explorer-1       --> reuse `shared/target_profile.md` from `--reference` when compatible, or
                             inspect model `config.json` & engine hot paths once --> `target_profile.md`
        Experimenter     --> reuse `shared/experiment_runbook.md` when compatible, or inspect live chip
                             SKU, interconnect (`topo`), NUMA, & caches once --> `experiment_runbook.md`
        Workgroups       --> maintain continuous warm conversations, consult `knowledge_base` +
                             `target_profile.md` + `experiment_runbook.md` on demand
                             --> screen kernels/slices fast (`reference`) --> verify warm-server parity (`valid`)
                             --> synthesize orthogonal `mature` wins into one customized inference codebase
        sidecar-checker  --> 1-step isolated cross-family blind `Checker` verification & sign-off
        sidecar-watchdog --> zero-idle-token `Auditor` telemetry pulses + blind-checked `Checker` repairs
    """

    workflow_name = "task-inference"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, DEFAULT_PROMPTS_DIR)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        KNOWLEDGE_BASE_DIR,
        DEFAULT_KNOWLEDGE_BASE_DIR,
    )

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Bind inference `knowledge_base`, shared profile/runbook docs, and persistent kernel cache."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inference_cache_directory = self.shared_cache.workflow_dir(
            self.workflow_name
        ).resolve()

    def extra_prompt_context(self) -> dict[str, object]:
        """Expose session `target_profile.md` and persistent inference compiler cache paths."""
        cache_dir = getattr(self, "inference_cache_directory", None)
        if cache_dir is None:
            cache_dir = self.shared_cache.workflow_dir(self.workflow_name).resolve()
        return {
            **super().extra_prompt_context(),
            "inference_cache_dir": cache_dir,
            "inference_kb_dir": KNOWLEDGE_BASE_DIR.resolve(),
        }
