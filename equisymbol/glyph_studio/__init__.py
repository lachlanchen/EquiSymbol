"""Optional visual decisions on one instance of the local Glyph Studio."""

from contextlib import contextmanager

from . import profile


@contextmanager
def session(use_writer=True):
    """One task switch at a time. Release the body even after a failed request."""
    profile.enable()
    from equisymbol.studio_ink import desk
    from .illustrated import Studio

    with desk.session(use_writer) as application:
        yield Studio(application, profile.DRAWINGS)
