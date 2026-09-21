"""Training entry points.

Import policy.  The Hydra entry point needs ``hydra``, and the two regression
modules need ``lightning``; the classification / Papangelou path needs neither.
Importing them eagerly here made ``rtt_tpp.training.logistic_papangelou``
unusable in an environment where either package is missing or fails to build,
which has nothing to do with what that module does.  They are therefore imported
defensively: whatever is installed is re-exported as before, and touching a name
whose dependency is absent raises an error that says which package is missing
instead of a traceback from three modules away.
"""

from rtt_tpp.training.logistic_papangelou import (
    LearnedPapangelou,
    calibrate_level,
    fit_logistic,
)

__all__ = [
    "LearnedPapangelou",
    "calibrate_level",
    "fit_logistic",
]

_UNAVAILABLE: dict[str, ImportError] = {}

try:  # needs hydra
    from rtt_tpp.training.engine import main
except ImportError as exc:  # pragma: no cover - depends on the environment
    _UNAVAILABLE["main"] = exc
else:
    __all__.append("main")

try:  # needs lightning
    from rtt_tpp.training.janossy_regression_module import JanossyRegressionModule
    from rtt_tpp.training.kernel_energy_module import KernelEnergyRegressionModule
except ImportError as exc:  # pragma: no cover - depends on the environment
    _UNAVAILABLE["JanossyRegressionModule"] = exc
    _UNAVAILABLE["KernelEnergyRegressionModule"] = exc
else:
    __all__ += ["JanossyRegressionModule", "KernelEnergyRegressionModule"]


def __getattr__(name: str):
    """Explain a missing optional dependency instead of pretending it is absent."""
    if name in _UNAVAILABLE:
        raise ImportError(
            f"rtt_tpp.training.{name} is unavailable because an optional dependency "
            f"could not be imported: {_UNAVAILABLE[name]}. Install it, or use the "
            "classification path (rtt_tpp.training.logistic_papangelou), which does "
            "not need hydra or lightning."
        ) from _UNAVAILABLE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
