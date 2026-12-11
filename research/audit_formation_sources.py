"""Recount the physical inputs and measure held answer and component overlap."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from opencc import OpenCC

ROOT=Path(".local/multimodal/historical-glyph/formation-views")
PUBLIC=Path("evidence/multimodal/historical-glyph/formation-views")
sha=lambda b:hashlib.sha256(b).hexdigest()


def main():
    registry=json.loads((PUBLIC/"reservation.json").read_bytes())
    train,test=[json.loads((ROOT/(key+".json")).read_bytes()) for key in ("train","test")]
    for key in ("train","test"):
        assert sha((ROOT/(key+".json")).read_bytes())==registry[key]
    normalize=OpenCC("t2s").convert
    train_heads={normalize(r["head"]) for r in train}
    test_heads={normalize(r["head"]) for r in test}
    assert len(test_heads)==len(test) and not train_heads&test_heads
    paths={r["path"] for r in train}
    probes={r[v] for r in test for v in ("full","missing")}
    def verify(p):
        path=Path(p)
        assert sha(path.read_bytes())==path.stem
        with Image.open(path) as im:
            im.verify()
        return path.stem
    training_images={verify(p) for p in paths}
    test_images={verify(p) for p in probes}
    assert not training_images&test_images
    answers={r["answer"] for r in train}
    hits=0
    role_hits=0
    role_answers={r["answer"].split("图中收录")[0] for r in train if r["source"]=="desk-full"}
    for r in test:
        formation=(f"「{r['semantic']}」表义，「{r['phonetic']}」表音。" if r["kind"]=="compound" else r["shape"]+"。")
        role_hits+=formation in role_answers
        hits+=(formation+"图中收录："+"、".join(r["labels"])+"。") in answers
    by_head={}
    for r in train:
        if r["source"] in ("desk-full","desk-focused"):
            by_head.setdefault(r["head"],{})[r["source"]]=Path(r["path"]).stem
    proof=dict(train_records=len(train),train_families=len(train_heads),train_unique_images=len(training_images),
               test_families=len(test_heads),test_unique_images=len(test_images),family_overlap=0,pixel_overlap=0,
               whole_answer_seen=hits,formation_answer_seen=role_hits,
               distinct_second_views=sum(v["desk-full"]!=v["desk-focused"] for v in by_head.values()),
               inherited_kyoto_training_heads=sum(r["prior_kyoto"] for r in test),kinds=dict(Counter(r["kind"] for r in test)))
    (PUBLIC/"source-audit.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof)


if __name__=="__main__":
    main()
