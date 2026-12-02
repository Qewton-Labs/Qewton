"""Linear solves of the TensorMesh backend.

A linear handle keeps what a repeated solve can reuse. The Dirichlet nodes are fixed
when the handle is made, so its `Condenser` (which eliminates them) is made once;
their values are read at every solve. `solve(handle, reassemble_operator=False)`
then only assembles and condenses the load vector and, for a factorizing plan,
reuses the LU factors.

How the condensed system is solved is decided once, by `plan`:

- direct ``"lu"`` (the default): SuperLU factors on the CPU through torch-sla, kept
  for reuse (the solution goes back to the device of the mesh); on CUDA with cuDSS,
  cuDSS's LU instead, refactorized at every solve;
- other direct methods: ``"cholesky"`` and ``"ldlt"`` with cuDSS on CUDA,
  ``"umfpack"`` with SciPy on the CPU;
- iterative methods (default ``"gmres"``): torch-sla's PyTorch solvers on any
  device, which stop at ``||r|| <= max(atol, rtol ||b||)`` as `LinearSolverOptions`
  means it. SciPy's iterative solvers apply their own relative tolerance of 1e-5,
  so they are used only when asked for with ``backend_options={"backend": "scipy"}``.

`backend_options` go to torch-sla's solve and take precedence. A solve has
converged if the residual of the condensed system is finite (direct) or within the
tolerance (iterative). torch-sla does not report iteration counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from qewton.backends.fem.solve import (
    LinearSolverOptions,
    NonlinearSolverOptions,
    SolveBackend,
    SolveResult,
)
from qewton.backends.fem.tensormesh._common import (
    DirichletCondition,
    Function,
    LinearHandle,
    check_same_mesh,
    nodal_tensor,
)
from qewton.backends.fem.tensormesh._dependencies import sla_backends, tensormesh, torch
from qewton.backends.fem.tensormesh.form import (
    TensorMeshFormBackend,
    assemble_load,
    mass_matrix,
    _lower,
)

_DIRECT_BACKENDS = {"cholesky": "cudss", "ldlt": "cudss", "umfpack": "scipy"}


@dataclass(frozen=True)
class SolverPlan:
    """How the condensed systems of a handle are solved.

    `factorize` keeps LU factors for reuse; otherwise `arguments` go to torch-sla's
    solve. `iterative` says whether the tolerances of the options apply.
    """

    iterative: bool
    factorize: bool = False
    arguments: dict[str, Any] = field(default_factory=dict)


def _check_method(backend: str, method: str) -> None:
    allowed = sla_backends.BACKEND_METHODS.get(backend)
    if allowed is None:
        raise ValueError(f"Unknown torch-sla backend {backend!r}.")
    if method not in allowed:
        raise ValueError(
            f"The {backend} backend of torch-sla has no method {method!r}; it has "
            f"{', '.join(allowed)}."
        )


def _available(backend: str) -> bool:
    return bool(getattr(sla_backends, f"is_{backend}_available", lambda: True)())


def _iterative_plan(options: LinearSolverOptions, extra: dict) -> SolverPlan:
    method = options.method or "gmres"
    backend = extra.pop("backend", "pytorch")
    _check_method(backend, method)
    arguments = {"backend": backend, "method": method, "maxiter": options.max_iter}
    return SolverPlan(iterative=True, arguments={**arguments, **extra})


def _direct_plan(options: LinearSolverOptions, extra: dict, device: Any) -> SolverPlan:
    method = options.method or "lu"
    backend = extra.pop("backend", None)
    on_cuda = getattr(device, "type", str(device)) == "cuda"
    if backend is None and method == "lu":
        if on_cuda and _available("cudss"):
            backend = "cudss"
        elif _available("scipy"):
            return SolverPlan(iterative=False, factorize=True, arguments=extra)
        else:
            raise ValueError("A direct LU solve needs SciPy (or cuDSS on CUDA).")
    backend = backend or _DIRECT_BACKENDS.get(method)
    if backend is None:
        raise ValueError(f"Unknown direct method {method!r}.")
    _check_method(backend, method)
    if not _available(backend):
        raise ValueError(
            f"The direct method {method!r} needs torch-sla's {backend} backend, which "
            "is not available here."
        )
    return SolverPlan(
        iterative=False, arguments={"backend": backend, "method": method, **extra}
    )


def plan(options: LinearSolverOptions, device: Any) -> SolverPlan:
    """The solver plan for `options` on `device`; see the module docstring."""
    if options.preconditioner not in (None, "none"):
        raise NotImplementedError(
            "TensorMesh's sparse solvers do not support choosing a preconditioner."
        )
    extra = dict(options.backend_options)
    if options.kind == "iterative":
        return _iterative_plan(options, extra)
    if options.kind == "direct":
        return _direct_plan(options, extra, device)
    raise ValueError(f"Unknown kind of linear solver {options.kind!r}.")


def _dirichlet_data(conditions: Sequence[DirichletCondition], mesh: Any):
    """The mask of constrained nodes and their values; later conditions win."""
    mask = torch.zeros(mesh.n_points, dtype=torch.bool, device=mesh.points.device)
    values = torch.zeros_like(mesh.points[:, 0])
    for condition in conditions:
        mask = mask | condition.mask
        values = torch.where(condition.mask, nodal_tensor(condition.value, mesh), values)
    return mask, values


class TensorMeshSolveBackend(SolveBackend):
    """Solves the discrete systems of the TensorMesh backend; see the module
    docstring for what is reused and how systems are solved."""

    plan = staticmethod(plan)

    # region Solver handles
    @staticmethod
    def create_linear_solver(
        a: Any,
        L: Any,
        bcs: Sequence[DirichletCondition],
        u: Function,
        options: LinearSolverOptions,
    ) -> LinearHandle:
        """Creates a reusable handle for the linear problem a(u, v) = L(v).

        Args:
            a: The bilinear form.
            L: The linear form.
            bcs: The Dirichlet boundary conditions.
            u: The function the solution is written into.
            options: The solver configuration.
        """
        if _lower(a)[0] != 2:
            raise ValueError("The bilinear form `a` must contain a trial function.")
        if _lower(L)[0] != 1:
            raise ValueError("The linear form `L` must not contain a trial function.")
        mesh = u.function_space.mesh
        for form in (a, L):
            check_same_mesh(mesh, form.measure.mesh)
        for condition in bcs:
            check_same_mesh(mesh, condition.function_space.mesh)
        mask, _ = _dirichlet_data(bcs, mesh)
        return LinearHandle(
            a,
            L,
            tuple(bcs),
            u,
            options,
            plan(options, mesh.points.device),
            tensormesh.Condenser(mask),
        )

    @staticmethod
    def create_nonlinear_solver(
        F: Any,
        u: Any,
        bcs: Sequence[Any],
        J: Any,
        options: NonlinearSolverOptions,
    ) -> Any:
        raise NotImplementedError("Nonlinear solves are not supported by TensorMesh yet.")

    @staticmethod
    def solve(handle: Any, reassemble_operator: bool = True) -> SolveResult:
        """Runs the solver of a handle; see `SolveBackend.solve`."""
        if not isinstance(handle, LinearHandle):
            raise TypeError(
                f"Unsupported TensorMesh solver handle: {type(handle).__name__}"
            )
        mesh = handle.solution.function_space.mesh
        _, values = _dirichlet_data(handle.boundary_conditions, mesh)
        handle.condenser.update_dirichlet(values)
        load_terms = _lower(handle.linear_form)[1]
        if reassemble_operator or handle.operator is None:
            handle.operator = TensorMeshFormBackend.assemble(handle.bilinear_form)
            handle.load_matrix = mass_matrix(mesh)
            rhs = assemble_load(load_terms, mesh, handle.load_matrix)
            handle.condensed, free_rhs = handle.condenser(handle.operator, rhs)
            handle.factorization = None
        else:
            rhs = assemble_load(load_terms, mesh, handle.load_matrix)
            free_rhs = handle.condenser.condense_rhs(rhs)

        free_solution, tolerance = _solve_free(handle, free_rhs)
        handle.solution.values.copy_(handle.condenser.recover(free_solution))
        residual = float(
            torch.linalg.vector_norm(handle.condensed @ free_solution - free_rhs)
        )
        converged = math.isfinite(residual) and (
            tolerance is None or residual <= tolerance
        )
        return SolveResult(
            solution=handle.solution,
            converged=converged,
            iterations=0,
            residual_norm=residual,
            info={
                "iterations_available": False,
                "tolerance": tolerance,
                "factorized": handle.plan.factorize,
                **{k: v for k, v in handle.plan.arguments.items() if k != "maxiter"},
            },
        )

    # endregion


def _solve_free(handle: LinearHandle, free_rhs: Any) -> tuple[Any, float | None]:
    """The solution of the condensed system, and the tolerance it had to meet
    (None for a direct solve)."""
    current = handle.plan
    if current.factorize:
        if handle.factorization is None:
            handle.factorization = handle.condensed.lu()
        return handle.factorization.solve(free_rhs), None
    if not current.iterative:
        return handle.condensed.solve(free_rhs, **current.arguments), None
    options = handle.options
    tolerance = max(
        options.atol, options.rtol * float(torch.linalg.vector_norm(free_rhs))
    )
    arguments = {"atol": tolerance, **current.arguments}
    return handle.condensed.solve(free_rhs, **arguments), tolerance
