"""Training and serving agree on exactly which symbols can be typed, read and copied."""
from dataclasses import dataclass

from radial.stream_codec import (START,END,USER,ASSISTANT,PICTURE,SOURCE,SYSTEM,
                                 READ,FORM,LIMIT,V)

# Reserved controls occupy the top 16 positions of the 14-bit address space.
# The two spare bits in an on-disk word describe its role during optimization.
SUPERVISE=1<<14
ADDRESS=1<<15
ID_MASK=V-1
ROLES={'system':SYSTEM,'user':USER,'assistant':ASSISTANT,'source':SOURCE,'image':PICTURE,
       'history':ASSISTANT,'lookup':ASSISTANT}
COPY_ROLES=('user','source','image')


@dataclass(frozen=True)
class Turn:
    role:str
    text:str
    field:str=''


def encode_turn(codec,turn,*,flags=False):
    """No Unicode text can introduce a privileged role or a lookup."""
    if turn.role not in ROLES or not isinstance(turn.text,str):
        raise ValueError('Expected a known role and text')
    if turn.role=='lookup':
        if not turn.text or not turn.field:
            raise ValueError('Missing request address')
        content=[READ,*codec.encode(turn.text),FORM,*codec.encode(turn.field)]
    else:
        if turn.field:
            raise ValueError('Only requests carry a field')
        content=codec.encode(turn.text)
    if flags and turn.role in COPY_ROLES:
        content=[v|ADDRESS for v in content]
    content.append(END)
    if flags and turn.role in ('assistant','lookup'):
        content=[v|SUPERVISE for v in content]
    return [ROLES[turn.role],*content]


def input_frame(codec,turns):
    ids=[START]
    for turn in turns:
        ids.extend(encode_turn(codec,turn,flags=True))
    ids.append(ASSISTANT)
    return [i&ID_MASK for i in ids],[bool(i&ADDRESS) for i in ids]


def split_request(codec,sequence):
    """Read one model-written address. Malformed sequences have no side effects."""
    if len(sequence)<5 or sequence[0]!=READ or sequence[-1]!=END or sequence.count(FORM)!=1:
        raise ValueError('Incomplete lookup')
    idx=sequence.index(FORM)
    try:
        a,b=codec.decode(sequence[1:idx]),codec.decode(sequence[idx+1:-1])
    except (ValueError,UnicodeError) as ex:
        raise ValueError('Unreadable address') from ex
    if not (a.strip() and b.strip()) or len(a)>96 or len(b)>64 or any(not c.isprintable() for c in a+b):
        raise ValueError('Unusable address')
    return a,b
