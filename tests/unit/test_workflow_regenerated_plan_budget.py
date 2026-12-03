"""Reject insufficient regenerated-plan budgets before any backend call."""
import pytest

from agentinputlab import RunConfig
from agentinputlab.contracts import ExecutionBudget
from agentinputlab.workflows import WorkflowConfig, inspect_workflow


@pytest.mark.parametrize("benchmark,split,minimum", [
    ("bfcl.v3.simple_python", "test", 3),
    ("longbench.qasper", "test", 3),
    ("beir.fiqa_2018", "test", 2),
])
@pytest.mark.parametrize("shortfall", ["calls", "tokens", "none"])
def test_regenerated_plan_budget_accounts_for_static_prediction(benchmark, split, minimum, shortfall):
    budget = ExecutionBudget(
        max_model_calls=minimum - (shortfall == "calls"),
        max_output_tokens=minimum - (shortfall == "tokens"),
    )
    run = RunConfig("plan.plan_and_budget.native_regenerated_soft_budget", budget=budget,
        backend={"model_id": "inert-fixture", "base_url": "http://127.0.0.1:1/v1",
                 "deployment_identity": {"revision": "inert-fixture"},
                 "capabilities": ["completion", "json_object", "tool_calling"]})
    workflow = WorkflowConfig(run, {"kind": "benchmark", "benchmark_id": benchmark,
                                   "split": split, "limit": 1})

    observation = inspect_workflow(workflow, _inspect_data=False)
    check = next(x for x in observation["checks"] if x["check"] == "input_and_budget")
    if shortfall == "none":
        assert check["status"] == "ready"
        assert check["details"]["minimum_model_calls"] == minimum
    else:
        assert check["status"] == "blocked"
        assert f"at least {minimum}" in check["error"]["message"]
        assert not observation["can_attempt"] and not observation["can_prepare"]

    assert not observation["endpoint_probed"]
    assert observation["model_calls"] == observation["downloads"] == 0
    assert observation["real_acceptance_passed"] is None
    assert workflow.run.budget == budget
