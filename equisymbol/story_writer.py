"""Question, page and reply as drawings with per-letter source witnesses."""

from dataclasses import dataclass
import math
import torch

from radial.stream_folio import Folio
from . import continuing_ink as m


def identity(cell):
    return cell.width, cell.height, cell.rgba


@dataclass(frozen=True)
class Reply:
    surface: Folio | None
    evidence: Folio | None
    stop: str
    trace: tuple
    crossings: tuple[int, ...]


@dataclass(frozen=True)
class Reading:
    observation: object
    question: object
    x: torch.Tensor
    signal: torch.Tensor
    bank: tuple
    raw: tuple
    ends: frozenset
    size: int

    @torch.inference_mode()
    def write(self, writer, *, disable=False):
        if self.size != writer.size:
            raise ValueError("Bad alphabet")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.x.is_cuda):
            raw = writer.generate(self.x, self.signal, len(self.bank), disable=disable)
        return self.interpret(raw[0].tolist())

    def interpret(self, choices):
        ans = []
        cuts = []
        trace = []
        crosses = []
        stop = "cap"
        for t, row in enumerate(choices):
            code, route, site = [int(i) for i in row[:3]]
            p, part, draw, gate, total = row[3:]
            if not (
                0 <= draw <= p + 1e-5
                and 0 < part <= p + 1e-5
                and p <= 1.00001
                and 0 <= gate < 1
                and abs(total - 1) < 1e-4
                and all(math.isfinite(i) for i in row)
            ):
                raise ArithmeticError("Invalid writing weights")
            trace.append((code, route, site, p, part, draw, gate, total))
            if not code:
                if route or site != -1:
                    raise ArithmeticError("A stop is a literal")
                stop = "eos"
                break
            if t == m.LIMIT:
                break
            cell = self.bank[code]
            if route == 0:
                if site != -1 or not 0 < code < self.size:
                    raise ArithmeticError("Unknown literal drawing")
                taken = cell
            else:
                if (
                    route not in (1, 2)
                    or not 0 <= site < len(self.raw)
                    or self.raw[site] is None
                ):
                    raise ArithmeticError("Invalid source address")
                taken = self.raw[site]
                if route == 2:
                    if site == 0 or t == 0 or self.raw[site - 1] is None:
                        raise ArithmeticError("Continuation crossed a field boundary")
                    if site in self.ends:
                        crosses.append(t)
            ans.append(cell)
            cuts.append(taken)
        if stop != "eos" and len(trace) != m.LIMIT + 1:
            raise ArithmeticError("Missing stop decision")
        if not ans:
            return Reply(None, None, stop, tuple(trace), tuple(crosses))
        return Reply(
            Folio(tuple(ans)), Folio(tuple(cuts)), stop, tuple(trace), tuple(crosses)
        )


class Desk:
    """Share one eager Root call across as many answering policies as needed."""

    def __init__(self, camera, alphabet):
        self.camera = camera
        self.bank = (None, *alphabet.strip_labels().cells)
        self.codes = {identity(x): i for i, x in enumerate(self.bank) if i}
        if len(self.codes) + 1 != len(self.bank):
            raise ValueError("Repeated training picture")
        self.net = camera.system.attention.scorer
        if camera.mode != "words" or camera.system.attention.buffers:
            raise ValueError("Use the eager eight-answer network")

    @torch.inference_mode()
    def read(self, source, question):
        with self.camera.lock:
            session = self.camera.open(source)
            with m.observations(self.net) as views:
                step = session.ask(question)
            page = step.observation.original
            q = step.observation.question
            seen = session.last_picture
            observed = seen.source if seen is not None else q
            proposals = page.stream(0, len(page), proposed=True)
            originals = page.stream(0, len(page))
            windows = step.observation.windows
            z = m.stack(views, windows, len(q), len(page))
            cuts = frozenset(len(q) + 1 + w.first for w in windows[1:])
            raw = (*observed.cells, None, *originals.cells)
            letters = [*self.bank]
            lookup = self.codes.copy()
            ids = []
            for cell in (*q.cells, None, *proposals.cells):
                if cell is None:
                    ids.append(0)
                    continue
                key = identity(cell)
                if key not in lookup:
                    lookup[key] = len(letters)
                    letters.append(cell)
                ids.append(lookup[key])
            if len(raw) != len(ids) or len(ids) != len(z):
                raise ArithmeticError("Misaligned page")
            x = torch.tensor([ids], device=z.device, dtype=torch.long)
            return Reading(
                step, seen, x, z[None], tuple(letters), raw, cuts, len(self.bank)
            )
