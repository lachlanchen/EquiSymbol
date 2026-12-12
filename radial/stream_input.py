"""The callable, learned input layer. All image decisions are internal."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from torch import nn

from radial.stream_reader import GlyphReader
from radial.stream_symbols import packet,unpack
from radial.stream_vision import Stream

DEFAULT=Path(__file__).resolve().parents[1]/'models'/'glyph-stream'


@dataclass(frozen=True)
class BalancedStream(Stream):
    changes: tuple = ()

    def payload(self):
        return dict(**super().payload(),corrected_bits=list(self.changes))


class Input(nn.Module):
    def __init__(self,reader):
        super().__init__()
        self.reader=reader
        self.codec=reader.codec

    @classmethod
    def load(cls,root=DEFAULT,device='cpu',*,private=None):
        return cls(GlyphReader.load(root,device,private=private)).eval()

    def forward(self,value):
        if isinstance(value,dict) and 'format' in value:
            symbols=unpack(value,self.codec)
            stream=self.reader.inject(ids=symbols.ids)
            return BalancedStream(stream.text,stream.ids,stream.spans,(),'balanced',stream.alphabet,
                                  changes=symbols.changes)
        if isinstance(value,dict) and 'alphabet' in value:
            if value['alphabet']!=self.codec.sha:
                raise ValueError('Symbol table differs')
            value={k:v for k,v in value.items() if k!='alphabet'}
        return self.reader(value)

    def output(self,ids):
        # A sampled token sequence need not be the shortest segmentation.
        # Preserve the raw sequence in the decoder record. This is the
        # canonical surface representation that can re-enter the model.
        return self.reader.emit(self.codec.decode(tuple(ids)),'generated')


def main():
    parser=argparse.ArgumentParser(description='Read an image or a symbol stream')
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--image',type=Path)
    src.add_argument('--text')
    src.add_argument('--stream',type=Path,help='JSON object containing ids, codepoints, or balanced symbols')
    parser.add_argument('--model',type=Path,default=DEFAULT)
    parser.add_argument('--signs',type=Path,help='Optional separately trained historical inventory')
    parser.add_argument('--write-symbols',type=Path,help='Write a redundant, error-correcting stream')
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args()
    import torch
    import cv2
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    net=Input.load(args.model,private=args.signs)
    x=(args.text if args.text is not None else args.image.read_bytes() if args.image
       else json.loads(args.stream.read_bytes()))
    value=net(x)
    if args.write_symbols:
        args.write_symbols.write_text(json.dumps(packet(value))+'\n',encoding='utf-8')
    print(json.dumps(value.payload(),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
