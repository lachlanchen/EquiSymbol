"""A visual label can retain the exact form while sharing a language key."""

from dataclasses import dataclass
from equisymbol import visual_grid as g


@dataclass(frozen=True)
class Forms:
    grid: g.Grid
    aliases: dict[str, str]
    new: dict[str, str]

    def __post_init__(self):
        keys = self.grid.codes
        # Aliases are one-step assignments, not recursive text substitutions.
        for ch, parent in self.aliases.items():
            if len(ch) != 1 or ch == parent or keys.get(parent, -1) < g.EXT:
                raise ValueError("Each alias needs an existing extension parent")
        labels = set(self.new.values())
        if len(self.new) != len(labels) or labels & keys.keys():
            raise ValueError("A new optical form needs its own distinct address")
        for base, ch in self.new.items():
            if self.aliases.get(ch) != base:
                raise ValueError("The new form must map back to this base")
        if any(x not in keys and x not in labels for x in self.aliases):
            raise ValueError("Inaccessible alias")

    @property
    def codes(self):
        return {
            **self.grid.codes,
            **{b: g.N + self.grid.codes[a] for a, b in self.new.items()},
        }

    @property
    def split(self):
        return [self.grid.keys[g.EXT + i] in self.new for i in range(g.N)]

    def body(self, marks):
        return marks.translate(str.maketrans(self.aliases))


def table(lines):
    result = {}
    for line in lines.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        original, choices = line.split("\t")
        if len(original) != 1 or original in result:
            raise ValueError("Not a character table")
        result[original] = tuple(choices.split())
    return result


def assign(grid, bank, tosimplified, totraditional):
    """Existing addresses always take priority, then at most one added form per slot."""
    aliases = {}
    eligible = {}
    for ch, variants in tosimplified.items():
        if len(variants) != 1 or len(ch) != 1 or not ch.isprintable() or ch not in bank:
            continue
        (v,) = variants
        if ch == v or grid.codes.get(v, -1) < g.EXT:
            continue
        if ch in grid.codes:
            aliases[ch] = v
        else:
            eligible.setdefault(v, []).append(ch)

    assigned = {}
    for v, candidates in sorted(eligible.items()):
        order = totraditional.get(v, ())
        selected = min(
            candidates,
            key=lambda t: (order.index(t) if t in order else len(order), ord(t)),
        )
        assigned[v] = selected
        aliases[selected] = v
    return Forms(grid, aliases, assigned)
