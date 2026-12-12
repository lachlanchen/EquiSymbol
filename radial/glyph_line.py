"""A compact optical transducer with an exact small-alphabet CTC training loss.

Code point indexes are zero-based. The extra CTC blank lives outside this
vocabulary. The same label must be assigned the same local index on repeats.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LineConfig:
    groups: int = 176
    size: int = 128
    rank: int = 80
    width: int = 192
    height: int = 32
    stride: int = 4


def small_ctc(local, codes, lengths):
    """Return NLL per line for selected [blank, y1, ..., yK] log probabilities.

    All times have the same length. Duplicated and unused columns are legal.
    Each compatible path contains one factor at every frame, so renormalizing
    the smaller alphabet multiplies all path masses by the same product.
    """
    b, t, v = local.shape
    k = v-1
    if codes.shape != (b,k) or lengths.shape != (b,):
        raise ValueError("Target and selected frame dimensions disagree")
    first = (codes[:, :, None] == codes[:, None, :]).int().argmax(2)+1
    # Native CTC backward assumes a normalized log-softmax.
    z = torch.logsumexp(local, -1)
    unit = local-z.unsqueeze(-1)
    base = F.ctc_loss(unit.transpose(0,1).contiguous(), first,
                      torch.full_like(lengths, t), lengths, reduction="none")
    return base-z.sum(1)


def conv(i, j, s=(1,1)):
    return nn.Sequential(nn.Conv2d(i, j, 3, stride=s, padding=1, bias=False),
                         nn.BatchNorm2d(j), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.transform = nn.Sequential(conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))
        nn.init.constant_(self.transform[-1].weight, .5)

    def forward(self,x):
        return F.silu(self.transform(x)+x)


class GlyphLine(nn.Module):
    """Predict a CTC symbol stream directly from a soft strip of dark-on-light ink."""
    def __init__(self, cfg=LineConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.trunk = nn.Sequential(
            conv(1,32,(2,2)), Residual(32),
            conv(32,64,(2,2)), Residual(64), Residual(64),
            conv(64,96,(2,1)), Residual(96), Residual(96),
            conv(96,128,(2,1)), Residual(128), Residual(128),
            nn.Conv2d(128,d,(2,1),bias=False), nn.BatchNorm2d(d), nn.SiLU(),
            nn.Conv2d(d,d,(1,3),padding=(0,1),bias=False),nn.BatchNorm2d(d))
        self.project = nn.Linear(d, 1+cfg.groups+cfg.rank)
        nn.init.constant_(self.project.bias[0], 1.5)
        self.weight = nn.Parameter(torch.empty(cfg.groups, cfg.size, cfg.rank))
        nn.init.normal_(self.weight, std=1/math.sqrt(cfg.rank))

    def optical_features(self, ink):
        if ink.ndim != 4 or ink.shape[1:3] != (1,self.cfg.height):
            raise ValueError("Expected a batch of one-channel line images")
        h = self.trunk((ink-.25)*2).squeeze(2).transpose(1,2)
        fields = self.project(h)
        gate, groups, query = fields.split((1,self.cfg.groups,self.cfg.rank), dim=-1)
        return gate.squeeze(-1), groups, query

    def aligned(self, features, codes, lengths, centers):
        gate, groups, query = features
        mask = torch.arange(codes.size(1), device=codes.device)[None] < lengths[:, None]
        rows = torch.arange(codes.size(0), device=codes.device)[:,None]
        centers = centers.clamp(0, gate.size(1)-1)
        # This warmup uses known glyph positions. Blank frames see no identity loss.
        target = torch.zeros_like(gate).scatter_add_(1, centers, mask.to(gate.dtype)).clamp_max_(1)
        gate_loss = F.binary_cross_entropy_with_logits(-gate.float(), target.float())
        g = codes // self.cfg.size
        s = codes % self.cfg.size
        logits = groups[rows, centers]
        keys = self.weight.to(query.dtype)[g]
        slot = torch.matmul(keys, query[rows, centers].unsqueeze(-1)).squeeze(-1)
        first = F.cross_entropy(logits.float().transpose(1,2), g, reduction="none")
        second = F.cross_entropy(slot.float().transpose(1,2), s, reduction="none")
        return 2*gate_loss + ((first+second)*mask).sum()/mask.sum().clamp_min(1)

    def selected(self, features, codes):
        gate, groups, query = features
        b, t, _ = groups.shape
        row, col = codes // self.cfg.size, codes % self.cfg.size
        gather = lambda keys: keys[:, None].expand(-1,t,-1)
        root = F.log_softmax(groups.float(), -1).gather(2,gather(row))
        keys = self.weight.to(query.dtype)[row].flatten(1,2)
        slots = torch.bmm(query,keys.transpose(1,2)).view(b,t,-1,self.cfg.size)
        conditional = F.log_softmax(slots.float(), -1).gather(3,gather(col).unsqueeze(-1)).squeeze(-1)
        blank = F.logsigmoid(gate.float()).unsqueeze(-1)
        mass = F.logsigmoid(-gate.float()).unsqueeze(-1)+root+conditional
        return torch.cat((blank, mass), -1)

    def dense(self, features):
        gate, groups, query = features
        slots = F.linear(query, self.weight.flatten(0,1)).unflatten(-1, (self.cfg.groups,self.cfg.size))
        lp = (F.log_softmax(groups.float(),-1).unsqueeze(-1) + F.log_softmax(slots.float(),-1)).flatten(-2)
        return torch.cat((F.logsigmoid(gate.float()).unsqueeze(-1),
                          F.logsigmoid(-gate.float()).unsqueeze(-1)+lp), -1)

    def forward(self, ink, codes, lengths, centers=None, alignment=0.):
        feat = self.optical_features(ink)
        loss = ink.new_zeros(())
        if alignment:
            loss = loss + alignment*self.aligned(feat, codes, lengths, centers)
        if alignment < 1:
            selected = self.selected(feat,codes)
            nll = small_ctc(selected,codes,lengths)
            loss = loss + (1-alignment)*nll.sum()/lengths.sum().clamp_min(1)
        return loss

    @torch.no_grad()
    def winners(self, features, shortlist=2):
        """Exact frame modes. A group's total mass upper bounds any member."""
        gate, groups, query = features
        blank = F.logsigmoid(gate.float())
        roots = F.logsigmoid(-gate.float()).unsqueeze(-1)+F.log_softmax(groups.float(),-1)
        b,t,g = roots.shape
        best = blank.flatten().clone()
        choice = torch.zeros_like(best,dtype=torch.long)
        if not 1 <= shortlist < g:
            raise ValueError("Choose fewer groups than the inventory")
        # Indexed work only for frames where a symbol could strictly beat blank.
        val, loc = roots.flatten(0,1).topk(shortlist+1,-1)
        # Find the UTF index among tied maxima using the ordinary dense tie convention.
        active = (val[:,0] > best).nonzero().flatten()
        keys = self.weight[loc[active,:shortlist]]
        q = query.flatten(0,1)[active]
        logits = (keys * q[:,None,None,:]).sum(-1)
        cond, j = F.log_softmax(logits.float(),-1).max(-1)
        mass = cond+val[active,:shortlist]
        top = mass.amax(-1)
        label = loc[active,:shortlist]*self.cfg.size+j+1
        token = torch.where(mass==top[:,None],label,torch.iinfo(torch.int64).max).amin(-1)
        choice[active] = torch.where(top>best[active],token,0)
        best[active] = torch.maximum(top,best[active])
        missed = active[val[active,shortlist] >= best[active]]
        if missed.numel():
            inputs = [x.reshape(b*t,*x.shape[2:])[missed].unsqueeze(0) for x in (gate,groups,query)]
            score, who = self.dense(inputs).squeeze(0).max(-1)
            best[missed], choice[missed] = score, who
        return choice.view(b,t), best.view(b,t), missed.numel()


def collapse(index, score):
    """Return emitted IDs, frame centers and confidence estimates for CTC runs."""
    spans = []
    last = 0
    for i, (k, lp) in enumerate(zip(index, score)):
        if k and k != last:
            spans.append([int(k)-1, i, i+1, float(lp)])
        elif k:
            spans[-1][2] = i+1
            spans[-1][3] = max(spans[-1][3],float(lp))
        last = k
    return spans
