"""Optional tasks in the local studio. Each has a separate comparison."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Modes:
    # Both direct fingerprints are set only for a passing released state.
    direct_file: str | None = None
    direct_state: str | None = None
    paths: bool = False
    mixed: bool = False

    def __post_init__(self):
        if (self.direct_file is None) != (self.direct_state is None):
            raise ValueError("Expected both file digest and model signature")
        for value in (self.direct_file, self.direct_state):
            if value is not None and (
                len(value) != 64 or any(x not in "0123456789abcdef" for x in value)
            ):
                raise ValueError("Expected a lowercase SHA-256 digest")
        if not isinstance(self.paths, bool) or not isinstance(self.mixed, bool):
            raise ValueError("Expected boolean switches")

    @property
    def direct(self):
        return self.direct_file is not None

    @property
    def any(self):
        return self.direct or self.paths or self.mixed

    def flags(self):
        return {"recall": self.direct, "paths": self.paths, "paragraph": self.mixed}

    def accepts(self, action):
        return isinstance(action, str) and self.flags().get(action, False)


ACTIVE = Modes(
    direct_file="591e9de557e5a9ebb14af9fdfac5d5c70ba946d19a9a26ac1a2d04a6075abfc5",
    direct_state="ed396429193f7edb9d8301eb0418da4b899eea345c7dde1a1a7f432facc2c036",
    paths=True,
    mixed=False,
)
