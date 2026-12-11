"""Check public benchmark questions, passages and translations against new reading windows."""
import numpy as np
from tokenizers import Tokenizer

from research.native_copy_data import WORK, PUBLIC, TOKENIZER, read, sha, write
from research.native_question_overlap import panel_matcher
from research.public_qa_data import OUT, norm


def scan():
    reservation = OUT / "reservation.json"
    machine, patterns = panel_matcher(read(reservation))
    source = read(PUBLIC / "data.json")
    for name in ("train.json", "train.u16"):
        if sha(WORK / name) != source["files"][name]:
            raise ValueError("Reading training file differs")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    memory = np.memmap(WORK / "train.u16", dtype="<u2", mode="r")
    windows = read(WORK / "train.json")
    hits = set()
    for offset, prefix, length, _ in windows:
        token_ids = memory[offset:offset + prefix + length].tolist()
        text = tokenizer.decode(token_ids, skip_special_tokens=False)
        for _, addresses in machine.iter(norm(text)):
            hits.update(addresses)
    result = dict(reservation=sha(reservation), reading_data=sha(PUBLIC / "data.json"),
                  original_screen=sha(PUBLIC.parent / "question-exposure.json"),
                  windows=len(windows), tokens=len(memory), distinct_patterns=len(patterns),
                  hits=sorted(hits), method="Complete normalized strings within a single retained training window.")
    write(PUBLIC / "public-source-exposure.json", result)
    print(result["windows"], "windows,", len(hits), "matching benchmark fields", flush=True)


if __name__ == "__main__":
    scan()
