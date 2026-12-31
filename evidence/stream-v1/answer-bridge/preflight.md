# Restoring the fourth task

The first training check stopped when it tried to call an array as a function. The fourth task rehearses the [printed value objective](../return-value/). Its data loader used the same name for two objects, the original window targets and the method that returns a target address. The incoming training command had [separated them](../../../research/return_value/printed_targets.py). Loading these data as a library needed the same separation.

The revised [loader](../../../research/answer_bridge/learning.py) checks the host array against the integer tensor, preserves that array and makes the original method callable. The order of the 10,668 planned updates must match the first check's digest before proceeding. The [test](../../../tests/test_answer_bridge_objective.py) covers permuted addresses and rejection of a changed target.

The interrupted check used only training data and wrote no weights. The original failure log stays on the workstation with SHA-256 `2ab9ff38d9f8422ad4d4d8366fd6362703d7d3351a67a1ff69577a1e2a828706`. The [population](population.json) and [windows](course.json) are unchanged.
