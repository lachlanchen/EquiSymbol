"""Choose complete or partial replies from one call to a visual set reader."""

from dataclasses import dataclass

from . import list_choice, set_reader, turn_reader


@dataclass(frozen=True)
class Result:
    policy: list_choice.Decision
    answers: tuple[turn_reader.Answer, ...]  # decreasing rate

    def select(self, strategy="parts"):
        return tuple(
            sorted(
                self.answers[: self.policy.sizes[strategy]],
                key=lambda a: (a.left, a.right),
            )
        )


def decode(state: set_reader.Response):
    choice = list_choice.select(
        set_reader.identity(state.observation, state.page), state.proposal
    )
    if choice.picks("mode") != state.mode.pooled:
        raise ArithmeticError("Set decisions disagree")
    answers = tuple(
        turn_reader.quoted(state.observation, t.start, t.end, t.chance, None)
        for t in choice.ranking
    )
    return Result(choice, answers)


class Reader(set_reader.Reader):
    def ask(self, page, question):
        return decode(super().ask(page, question))
