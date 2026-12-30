"""A change in the document must not determine how we interpret a question."""

from .context_weights import Condition


class QuestionPolicy(Condition):
    """One reserved mark in place of the scene, in training and in service.

    Only the policy is page invariant. Both answer paths continue to use the
    observed page. The other input has the same channels and includes ordered
    blank marks and punctuation. Neither channel contains character labels.
    """

    def forward(self, page, query):
        if query.ndim != 2 or not query.shape[1]:
            raise ValueError("Expected a batch of nonempty questions")
        return super().forward(query.new_zeros((query.shape[0], 1)), query)
