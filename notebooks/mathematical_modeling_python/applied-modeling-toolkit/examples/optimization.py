"""Linear, mixed-integer, and transportation optimization."""

import numpy as np

from applied_modeling.optimization import LinearProgram, MixedIntegerProgram, TransportationProblem


farm = LinearProgram(
    objective=[400, 200, 250],
    A_ub=[
        [3.0, 1.0, 1.5],
        [0.8, 0.2, 0.3],
        [1.0, 1.0, 1.0],
    ],
    b_ub=[1000, 300, 625],
    maximize=True,
    variable_names=["crop_a", "crop_b", "crop_c"],
    inequality_names=["water", "labor", "land"],
).solve()
assert farm.success
assert np.isclose(farm.objective, 162_500)

selection = MixedIntegerProgram(
    objective=[9, 6, 5, 4],
    A=[[6, 4, 3, 2]],
    lower_constraints=[-np.inf],
    upper_constraints=[10],
    lower_bounds=0,
    upper_bounds=1,
    integrality=1,
    maximize=True,
    variable_names=["project_a", "project_b", "project_c", "project_d"],
).solve()
assert selection.success

transport = TransportationProblem(
    costs=[[2, 4], [3, 1]],
    supply=[5, 5],
    demand=[4, 6],
    source_names=["north", "south"],
    destination_names=["east", "west"],
).solve()
assert transport.success

print(f"LP objective: {farm.objective:.0f}")
print(farm.decisions.to_string())
print(farm.inequality_report[["slack", "shadow_price", "binding"]].to_string())
print(f"MILP objective: {selection.objective:.0f}")
print(f"transport cost: {transport.objective:.0f}")
