
from itertools import product
from skfuzzy import control as ctrl


def create_fuzzy_rules(probability, tool_wear,
                       temperature_difference, risk):

    rules = []

    levels = ["low", "medium", "high"]

    for p, w, t in product(levels, repeat=3):

        # Rule 1: High NN probability means high risk.
        if p == "high":
            output = "high"

        # Rule 2: Medium probability + high wear
        # or high temperature difference means high risk.
        elif p == "medium" and (
            w == "high" or t == "high"
        ):
            output = "high"

        # Rule 3: Low probability + low wear
        # + low temperature difference means low risk.
        elif (
            p == "low"
            and w == "low"
            and t == "low"
        ):
            output = "low"

        # Remaining combinations produce medium risk.
        else:
            output = "medium"

        rule = ctrl.Rule(
            probability[p]
            & tool_wear[w]
            & temperature_difference[t],
            risk[output]
        )

        rules.append(rule)

    return rules