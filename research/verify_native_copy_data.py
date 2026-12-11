"""Verify both original questions and complete training-window separation for each article."""
from collections import defaultdict
import sys

import numpy as np
from tokenizers import Tokenizer

from research.native_copy_data import PRIOR,PUBLIC,TOKENIZER,WORK,distinct_answers,norm,read,sha,source_file,write


def verify():
    sys.path.insert(0,str(PRIOR/"deps"))
    import ahocorasick
    data=read(PUBLIC/"data.json")
    if any(sha(WORK/k)!=v for k,v in data["files"].items()):
        raise ValueError("Prepared reading data changed")
    panel=read(WORK/"held.json")
    patterns=defaultdict(list)
    donors={case["key"]:case for case in panel}
    for lang in ("en","zh"):
        docs=read(source_file(lang,"dev"))["data"]
        official={lang+"/"+q["id"]:(d["title"],p["context"],q) for d in docs for p in d["paragraphs"] for q in p["qas"]}
        used=set()
        for case in (r for r in panel if r["lang"]==lang):
            if case["article"] in used or not distinct_answers(*case["questions"]):
                raise ValueError("Repeated article or ambiguous pair")
            used.add(case["article"])
            donor=donors[case["donor"]]
            if donor["article"]==case["article"] or donor["lang"]!=lang:
                raise ValueError("Incorrect donor")
            patterns[norm(case["passage"])].append(case["key"])
            for q in case["questions"]:
                article,passage,original=official[q["id"]]
                if article!=case["article"] or passage!=case["passage"] or q["question"]!=original["question"]:
                    raise ValueError("Original source differs")
                original_answers={a["text"].strip() for a in original["answers"]}
                if not set(q["answers"])<=original_answers or any(norm(a) in norm(donor["passage"]) for a in q["answers"]):
                    raise ValueError("Answer or donor differs")
                patterns[norm(q["question"])].append(q["id"])
    machine=ahocorasick.Automaton()
    for s,v in patterns.items():
        machine.add_word(s,v)
    machine.make_automaton()
    tok=Tokenizer.from_file(str(TOKENIZER))
    memory=np.memmap(WORK/"train.u16",dtype="<u2",mode="r")
    rows=read(WORK/"train.json")
    expected=0
    overlaps=[]
    for off,p,n,lang in rows:
        if off!=expected or not (0<p and 0<n<=48 and p+n<=448) or int(memory[off+p+n-1])!=2:
            raise ValueError("Training window offsets differ")
        expected=off+p+n
        text=tok.decode(memory[off:expected].tolist(),skip_special_tokens=False)
        overlaps.extend(v for _,v in machine.iter(norm(text)))
    if expected!=len(memory) or overlaps:
        raise ValueError(f"Training overlap or invalid final offset: {len(overlaps)}")
    write(PUBLIC/"verification.json",dict(data=sha(PUBLIC/"data.json"),articles=len(panel),questions=2*len(panel),
          training_windows=len(rows),packed_tokens=expected,full_question_or_passage_hits=len(overlaps),
          original_answers_and_donors_verified=True))
    print("Verified",len(panel),"article pairs against",len(rows),"actual native training windows")


if __name__=="__main__":
    verify()
