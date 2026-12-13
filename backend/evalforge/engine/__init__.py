"""Core evaluation engine: templating, async execution, comparison, and seeding."""

from evalforge.engine.comparator import compare_runs, summarize_run
from evalforge.engine.runner import EvalRunner, compute_percentile, default_graders_for_dataset
from evalforge.engine.template import extract_variables, render_template

__all__ = [
    "EvalRunner",
    "compare_runs",
    "compute_percentile",
    "default_graders_for_dataset",
    "extract_variables",
    "render_template",
    "summarize_run",
]
