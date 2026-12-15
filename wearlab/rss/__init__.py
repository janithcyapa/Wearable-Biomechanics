"""Local, zero-SSA/TE/Poincare RSS engine integrated directly into wearlab."""

from wearlab.rss.engine import (
    PREFIX_TO_SHORT_CODE,
    load_builtin_profiles,
    run_rss_for_lift,
    run_rss_on_slice,
)

__all__ = [
    "PREFIX_TO_SHORT_CODE",
    "load_builtin_profiles",
    "run_rss_on_slice",
    "run_rss_for_lift",
]
