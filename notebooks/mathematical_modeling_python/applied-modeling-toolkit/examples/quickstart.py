"""Five-step workflow, scalar optimization, and local sensitivity."""

from applied_modeling import Assumption, FiveStepStudy, Variable
from applied_modeling.optimization import global_scalar_optimize
from applied_modeling.sensitivity import local_sensitivity


def solve_replacement(failure_scale: float, fixed_cost: float = 120.0):
    objective = lambda time: fixed_cost / time + failure_scale * time**2
    return global_scalar_optimize(objective, (0.25, 20.0))


study = FiveStepStudy(
    question="At what age should an asset be replaced to minimize annualized cost?",
    variables=[Variable("time", "year", "replacement age")],
    assumptions=[Assumption("failure cost grows quadratically", "failure_scale", 4.0)],
    objective="minimize annualized cost",
)
study.select("bounded one-variable optimization")
study.formulate(lambda time: 120.0 / time + 4.0 * time**2)
study.solve(lambda objective: global_scalar_optimize(objective, (0.25, 20.0)))
study.conclude(
    lambda result: f"Replace at approximately {result.x[0]:.3f} years; annualized cost is {result.objective:.3f}."
)
study.validate(complete=True)

sensitivity = local_sensitivity(
    lambda failure_scale: solve_replacement(failure_scale).x[0],
    {"failure_scale": 4.0},
    "failure_scale",
)

print(study.answer)
print(f"elasticity of replacement age to failure scale: {sensitivity.elasticity[0]:.3f}")
