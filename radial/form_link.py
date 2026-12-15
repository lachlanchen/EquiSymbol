"""Exact equal-distance addresses for a question and six illustrated fields."""

from functools import lru_cache

PACKET_BYTES = 46
POSITION_BITS = 319
ALPHABET = 320
STOP = 6
FIRST = (1 << POSITION_BITS) - 1


def _matrix():
    qr = {i * i % 19 for i in range(1, 19)}

    def entry(i, j):
        a, b = divmod(i, 16)
        u, v = divmod(j, 16)
        negative = bool(a and u and (u - a) % 19 not in qr)
        return int(negative) ^ ((b & v).bit_count() & 1)

    return tuple(sum(entry(i, j) << (j - 1) for j in range(1, 320)) for i in range(320))


POSITION = _matrix()
SYMBOL = tuple(sum(((a & k).bit_count() & 1) << (k - 1) for k in range(1, 8)) for a in range(1, 8))


@lru_cache(320)
def _position(x):
    for i, z in enumerate(POSITION):
        distance = (z ^ x).bit_count()
        if distance <= 79:
            return i, distance
    raise ValueError("Uncorrectable position")


def _nearest(x):
    for i, z in enumerate(SYMBOL):
        distance = (x ^ z).bit_count()
        if distance <= 1:
            return i, distance
    return None


DECODE = tuple(map(_nearest, range(128)))


class Link:
    """An endpoint is bound to the physical header order on that device."""

    def __init__(self, headers):
        h = tuple(headers)
        if (
            len(h) != 6
            or len(set(h)) != 6
            or not all(isinstance(t, bytes) and len(t) == 1024 and any(t) for t in h)
        ):
            raise ValueError("Require six distinct pictures")
        self.order = tuple(sorted(range(6), key=h.__getitem__))
        self.rank = tuple(self.order.index(i) for i in range(6))

    def encode(self, position, fields):
        fields = tuple(fields)
        if (not isinstance(position, int) or isinstance(position, bool)) or not 0 <= position < ALPHABET:
            raise ValueError("Invalid address")
        if (
            len(fields) > STOP
            or len(fields) != len(set(fields))
            or any((not isinstance(t, int) or isinstance(t, bool)) or not 0 <= t < STOP for t in fields)
        ):
            raise ValueError("Invalid plan")
        word = POSITION[position]
        for k in range(7):
            t = self.rank[fields[k]] if k < len(fields) else STOP
            word |= SYMBOL[t] << (POSITION_BITS + 7 * k)
        return word.to_bytes(PACKET_BYTES, "little")

    def decode(self, packet, length):
        if (
            not isinstance(packet, bytes)
            or len(packet) != 46
            or (not isinstance(length, int) or isinstance(length, bool))
            or not 1 <= length <= ALPHABET
        ):
            raise ValueError("Invalid frame or question length")
        msg = int.from_bytes(packet, "little")
        i, r = _position(msg & FIRST)
        if i >= length:
            raise ValueError("Outside the question")
        counts = [r]
        fields = []
        stopped = False
        used = 0
        msg >>= POSITION_BITS
        for _ in range(7):
            hit = DECODE[msg & 127]
            if hit is None:
                raise ValueError("Uncorrectable field")
            t, e = hit
            counts.append(e)
            if t == STOP:
                stopped = True
            elif stopped or used & (1 << t):
                raise ValueError("Noncanonical list")
            else:
                used |= 1 << t
                fields.append(self.order[t])
            msg >>= 7
        if not stopped:
            raise ValueError("Missing stop")
        return i, tuple(fields), tuple(counts)
