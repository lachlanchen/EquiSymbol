from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from equisymbol.visual_dialogue import two_pictures as r


class Update:
    active = False

    @contextmanager
    def apply_to(self, trunk):
        assert not self.active
        self.active = True
        try:
            yield
        finally:
            self.active = False


def prompt(n, prior=None):
    return SimpleNamespace(
        ids=((prior.content.ids + (r.prompt.END,)) if prior else ()) + (4, 9),
        planes=(None,) * n,
    )


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("pictures", [0, 1, 2, 3])
def test_weights_follow_the_same_conversation(reuse, pictures):
    class Baseline:
        def _generate(self, target, past, *args):
            return self.model.two.active, r.session.Past(target, object())

    class Dialogue(r.First, Baseline):
        source = history = None

    dialog = Dialogue()
    dialog.model = SimpleNamespace(two=Update(), trunk=None)
    dialog.reuse = reuse

    def write(target, prior=None):
        out, cache = dialog._generate(
            target, prior if reuse else None, 16, None, None, None
        )
        dialog.history = cache
        assert cache.paired == out and not dialog.model.two.active
        return out

    assert write(prompt(pictures)) == (pictures == 2)
    old = dialog.history
    assert write(prompt(pictures + 1, old), old) == (pictures == 2)
    assert write(prompt(1)) is False
    assert write(prompt(2)) is True
    with pytest.raises(ValueError):
        r.choose(prompt(2), r.session.Past(prompt(2), None))


def test_new_page_keeps_its_own_reader():
    class Baseline:
        def _generate(self, *args):
            return "from page", None

    class Dialogue(r.First, Baseline):
        source = object()

    d = Dialogue()
    assert d._generate(prompt(2), None, 16, None, None, None) == ("from page", None)
    assert not d.paired
