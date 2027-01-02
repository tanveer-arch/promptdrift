from promptdrift.engine.suggest import suggest_assertions_for_scenario
from promptdrift.models.capture import Interaction, Scenario


def test_min_length_accommodates_short_outputs():
    scenario = Scenario(id="short_output", input="Answer briefly", category="general")

    for output in ["A", "OK", "Yes", "True", "Hello", "Hello World"]:
        interaction = Interaction(
            id="1",
            provider="mock",
            model="m",
            prompt="p.txt",
            input="Answer briefly",
            output=output,
        )
        assertions = suggest_assertions_for_scenario(scenario, [interaction])
        minimum = next(a.value for a in assertions if a.type == "min_length")
        assert minimum <= len(output)


def test_min_length_multi_interaction_uses_shortest_output_floor():
    scenario = Scenario(id="multi_short", input="Answer briefly", category="general")
    interactions = [
        Interaction(id="1", provider="mock", model="m", prompt="p.txt", input="Answer briefly", output="OK"),
        Interaction(id="2", provider="mock", model="m", prompt="p.txt", input="Answer briefly", output="Hello World"),
    ]

    assertions = suggest_assertions_for_scenario(scenario, interactions)
    minimum = next(a.value for a in assertions if a.type == "min_length")
    assert minimum == 2
