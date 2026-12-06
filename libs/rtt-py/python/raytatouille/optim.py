"""Optimization (rtt-optim, ADR 0030): the variables of a system, its merit function and the
Levenberg-Marquardt run.

The merit function is part of the system (``System.optimization``: operands and generators;
variables are the Params and table rows marked variable). ``optimize`` returns an OptimResult
with a new System; the input is not changed. Its ``patch`` (RFC 6902) turns the input into the
result, so an Editor can apply it as one step and take it back with undo::

    import raytatouille as rt

    system = rt.load("singlet_optim.rtt.json")
    result = rt.optim.optimize(system)
    print(result.status, result.history.phi[-1])
    editor = rt.Editor(system)
    editor.apply(result.patch)   # the optimized system, one undo step
    editor.undo()                # back to the input

Results are bitwise the same for every number of ``threads``. ``cancel`` (a CancelToken) ends
the run with status CANCELLED and the last accepted state, not with an exception;
``progress(done, total, stage)`` is called with the stages "jacobian" and "optimize" (as in
raytatouille.trace). Units of the values: those of the field or row (mm, um, degree, ...).

Notes for use (ADR 0030, addendum #281):

- ``OptimizeOptions.function_precision`` (eps_f) sets only the step of the central differences,
  h = eps_f**(1/3) * max(|theta|, s) in internal values, with the scale s = |theta| at the start
  for a variable without bounds (1 with bounds; addendum #448); for a start at exactly 0, s = 1
  in the unit of the variable, but 1 mm / r_max**p for the coefficient of r**p of an even or odd
  asphere, toroid or cylinder (r_max the rim radius of the aperture; addendum #493). It is not a
  convergence test. The default 1e-9 gives h = 1e-3 * max(|theta|, s), a thousandth of the start
  value without bounds (a sag change of 1e-3 mm at the rim for an asphere coefficient at 0), and
  wide bounds widen the external step. A tiny start such as 1e-18 gives a tiny step: set a
  variable that should be 0 to exactly 0 (warning optim.variable_stalled otherwise). A merit
  function that changes over less than h (a working distance against a depth of focus below
  1 um) is seen only on average. A smaller eps_f shrinks h but must stay above the noise of the
  real aiming.
- The system aperture value (``object_na``, ``epd``) can be variable, and so can the dimensions
  of a surface aperture (Params since schema 0.11, ADR 0050), e.g. the stop radius with
  ``stop_size``. Aperture dimensions are never toleranced.
- An equality such as a fixed ``magnification`` or EFL as an operand with a large weight makes a
  narrow valley in which Levenberg-Marquardt creeps; state it as an exact constraint instead
  (``"constraint": "equal"`` at the operand, schema 0.13, ADR 0056; held to
  ``OptimizeOptions.constraint_tolerance``) or put it into the parameter table (an expression
  row, "solve", ADR 0029).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

from . import _core
from ._core import (
    MERIT_PRECISION,
    CoatingLibrary,
    GeneratorStats,
    GeneratorValue,
    IterationState,
    MaterialLibrary,
    MeritEvaluation,
    MeritFunction,
    OperandValue,
    OptimIterations,
    OptimizeOptions,
    OptimResult,
    OptimStatus,
    Severity,
    System,
    Variable,
    VariableValue,
)
from .errors import OptimError, RaytatouilleWarning
from .trace import Aiming, CancelToken, ProgressCallback

IterationCallback = Callable[[IterationState], object]
"""``on_iteration(state)`` of optimize(): called after every accepted solve (#378)."""

__all__ = [
    "MERIT_PRECISION",
    "GeneratorStats",
    "GeneratorValue",
    "IterationCallback",
    "IterationState",
    "MeritEvaluation",
    "MeritFunction",
    "OperandValue",
    "OptimError",
    "OptimIterations",
    "OptimResult",
    "OptimStatus",
    "OptimizeOptions",
    "Variable",
    "VariableValue",
    "optimize",
    "variables",
]


def _recording(user: IterationCallback, raised: list[BaseException]) -> IterationCallback:
    """``user`` with its exception recorded in ``raised`` (and re-raised, which ends the run as
    CANCELLED, #378), so that optimize() can report it."""

    def call(state: IterationState) -> object:
        try:
            return user(state)
        except BaseException as e:  # also KeyboardInterrupt: reported, not lost (#378)
            raised.append(e)
            raise

    return call


def variables(system: System) -> list[Variable]:
    """The unknowns of ``system`` in the order of ADR 0030, point 5: the variable rows of the
    parameter table in table order (a ``values`` row once per configuration), then the
    variable model Params. Each has the JSON pointer its value has in the edit form, the start
    value and the bounds (None if not set). A variable Param in an inactive node (ADR 0049) is
    no variable; optimize reports it with the warning optim.variable_inactive."""
    return _core.collect_variables(system)


def optimize(
    system: System,
    *,
    materials: MaterialLibrary | None = None,
    coatings: CoatingLibrary | None = None,
    options: OptimizeOptions | None = None,
    aiming: Aiming | None = None,
    threads: int | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressCallback | None = None,
    on_iteration: IterationCallback | None = None,
) -> OptimResult:
    """Optimizes the variables of ``system`` against its merit function (ADR 0030) with
    Levenberg-Marquardt. ``materials`` (None: only VACUUM, AIR and CONST:) and ``coatings``
    as in rt.compile; ``options`` the solver settings (None: the defaults of OptimizeOptions).
    ``aiming`` (rt.trace.Aiming) aims every ray of the merit function, as ``aiming`` of the
    analyses (ADR 0030, addendum #291); None takes ``options.aiming`` (default REAL).
    The system is copied before the run; the libraries are used by reference, so do not add
    catalogues to them from another thread during the run (as for every analysis).

    The result has the new ``system``, the ``patch`` from the input to it, the ``history`` of
    the solves (normalised merit ``phi`` per solve), the final values of the ``operands``,
    ``generators`` and ``variables`` and the ``diagnostics``. Its warnings (e.g.
    optim.parameter_at_bound, optim.rays_lost, rays.lost) are also issued as
    RaytatouilleWarning.

    ``on_iteration(state)`` (an IterationState) is called after every accepted solve, on the
    calling thread with the GIL, for a live display (#378): ``state.k`` and ``state.phi`` as in
    the history, ``state.values`` (NumPy, order of ``result.variables``) and ``state.patch``
    from the input to that state; apply it to a copy of the input to follow the run. It does not
    change the result. If it raises, the run ends like a cancellation (status CANCELLED, the
    state of that call) and the exception is reported as a RuntimeWarning, not raised; this holds
    for KeyboardInterrupt in the callback too.

    Raises CompileError if the system is invalid or does not compile at the start; OptimError
    with optim.no_variables (with the warnings optim.variable_inactive, ADR 0049) and/or
    optim.no_operands, or merit.operand_unsupported; the
    exception of an analysis at the start (ParaxialError, AnalysisError, NoStopError), or
    ValueError naming the operand or generator whose value is not defined at the start.
    """
    raised: list[BaseException] = []
    live = None if on_iteration is None else _recording(on_iteration, raised)
    run = OptimizeOptions() if options is None else options
    if aiming is not None:
        run = OptimizeOptions(max_iterations=run.max_iterations, ftol=run.ftol, xtol=run.xtol,
                              gtol=run.gtol, tau=run.tau,
                              function_precision=run.function_precision, aiming=aiming,
                              constraint_tolerance=run.constraint_tolerance)
    result = _core.optimize(system, materials, coatings, run, threads, cancel, progress, live)
    if raised:
        warnings.warn(
            f"on_iteration raised {raised[0]!r}; the run ended with status CANCELLED and the "
            "state of that call",
            RuntimeWarning,
            stacklevel=2,
        )
    for d in result.diagnostics:
        if d.severity == Severity.WARNING:
            warnings.warn(RaytatouilleWarning(d.message, d.code, d.location), stacklevel=2)
    return result
