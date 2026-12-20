"""Reconsider the update on each complete question, even in a conversation."""

from . import session, benefit


class Reader(session.Model):
    def __init__(self, proc, trunk, detector, *, delta, locator=None):
        if not isinstance(delta, benefit.Policy) or delta.coefficients is None:
            raise ValueError("A trained gain estimate is required")
        super().__init__(
            proc, trunk, detector, delta=delta, name="adaptive", locator=locator
        )

    def stream(self, page=None, *, reuse=False):
        # Keep physical prompts and follow-up history. Recompute key/value
        # tensors, since a different question can change all upper blocks.
        return session.Session(self, page, reuse=False)

    def decision(self):
        if self.delta.values is None or len(self.delta.values) != 1:
            raise ValueError("No single-prompt decision")
        v = float(self.delta.values.item())
        return dict(prediction=v, cost=benefit.COST, update_applied=v > benefit.COST)
