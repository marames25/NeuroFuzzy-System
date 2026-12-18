
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from .membership_functions import create_membership_functions
from .fuzzy_rules import create_fuzzy_rules


class FuzzySystem:

    def __init__(self):

        # Create fuzzy variables and membership functions.
        (
            self.probability,
            self.tool_wear,
            self.temperature_difference,
            self.risk
        ) = create_membership_functions()

        # Create fuzzy rules.
        rules = create_fuzzy_rules(
            self.probability,
            self.tool_wear,
            self.temperature_difference,
            self.risk
        )

        # Build the fuzzy control system.
        self.control_system = ctrl.ControlSystem(rules)

    def predict(self, failure_probability,
                tool_wear, temperature_difference):

        # Create a simulation for this prediction.
        simulation = ctrl.ControlSystemSimulation(
            self.control_system
        )

        # Provide the input values.
        simulation.input["probability"] = failure_probability
        simulation.input["tool_wear"] = tool_wear
        simulation.input["temperature_difference"] = (
            temperature_difference
        )

        # Run fuzzy inference.
        simulation.compute()

        # Get the numerical risk score.
        risk_score = simulation.output["risk"]

        # Calculate membership degrees for the output label.
        memberships = {
            "LOW": fuzz.interp_membership(
                self.risk.universe,
                self.risk["low"].mf,
                risk_score
            ),
            "MEDIUM": fuzz.interp_membership(
                self.risk.universe,
                self.risk["medium"].mf,
                risk_score
            ),
            "HIGH": fuzz.interp_membership(
                self.risk.universe,
                self.risk["high"].mf,
                risk_score
            )
        }

        # Select the label with the highest membership degree.
        risk_level = max(memberships, key=memberships.get)

        return {
            "risk_score": float(risk_score),
            "risk_level": risk_level
        }