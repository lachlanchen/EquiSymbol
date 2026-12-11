"""Run a free question with the learned page-evidence adapter on the local backbone."""
import argparse
import json
from pathlib import Path
from PIL import Image

from radial.vision_evidence import EvidenceChat
from radial.vision_evidence_serving import CONFIG
from radial.vision_chat import PROMOTED


def main():
    p=argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--image",type=Path)
    p.add_argument("--parent",type=Path,default=PROMOTED)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--max-tokens",type=int,default=160)
    args=p.parse_args()
    image=None
    if args.image:
        with Image.open(args.image) as im:
            image=im.convert("RGB")
    import torch
    torch.set_num_threads(2)
    value=EvidenceChat(args.device,args.parent,CONFIG).answer(args.question,image,args.max_tokens)
    print(json.dumps(value,ensure_ascii=False))


if __name__=="__main__":
    main()
