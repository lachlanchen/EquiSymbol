"""Aggregate from document totals, pairing seeds and held-out documents."""
import json
import math
from pathlib import Path

import numpy as np
from research.sweep import write


def aggregate(root,domain,arms):
    corpus=json.loads((root/f"{domain}-corpus.json").read_text())
    docs=corpus["splits"]["test"]
    sizes=np.array([d[2] for d in docs])
    tokens=np.array([d[3] for d in docs])
    # Bootstrap documents once; the same resamples apply to all methods.
    index=np.random.default_rng(341).integers(len(docs),size=(10000,len(docs)))
    outputs={}
    for end in ("updates","time"):
        measures={}
        panels={}
        for arm in arms:
            runs=[json.loads((root/f"{domain}-{seed}-{arm}.json").read_text()) for seed in (101,202,303)]
            endpoints=[r["endpoints"][end] for r in runs]
            original=[np.array(e["test"]["documents"]) for e in endpoints]
            for matrix,e in zip(original,endpoints):
                np.testing.assert_array_equal(matrix[:,0],tokens)
                np.testing.assert_allclose(matrix[:,1].sum()/tokens.sum(),e["test"]["nll"],rtol=1e-12)
            bits=np.stack([matrix[:,1]/math.log(2) for matrix in original])
            panels[arm]=bits
            scores=bits.sum(1)/sizes.sum()
            seconds=np.array([e["seconds"] for e in endpoints])
            steps=np.array([e["step"] for e in endpoints])
            measures[arm]=dict(bits_per_byte=scores.tolist(),mean=float(scores.mean()),
                parameters=runs[0]["parameters"],steps=steps.tolist(),seconds=seconds.tolist(),
                train_tokens_per_second=(2304*steps/seconds).tolist(),
                peak_bytes=[e["peak_bytes"] for e in endpoints])
        paired={}
        for a,b in [("radial","flat"),("radial","rank"),("radial","adaptive"),("radial","shuffled"),
                    ("radial","radial_nomem"),("flat","flat_nomem")]:
            if b not in panels:continue
            diffs=panels[a]-panels[b]
            by_doc=diffs.mean(0)
            delta=by_doc[index].sum(1)/sizes[index].sum(1)
            paired[a+"-"+b]=dict(mean=float(by_doc.sum()/sizes.sum()),ci95=np.quantile(delta,[.025,.975]).tolist(),
                                  seed_differences=(diffs.sum(1)/sizes.sum()).tolist())
        outputs[end]=dict(arms=measures,paired=paired)
    return dict(test_documents=len(docs),test_bytes=int(sizes.sum()),test_decisions=int(tokens.sum()),
                memory_bytes=corpus["memory_resident_array_bytes"],endpoints=outputs)


if __name__=="__main__":
    from research.sweep import ARMS
    result={domain:aggregate(Path("evidence/sweep"),domain,ARMS) for domain in ("python","wiki")}
    for size in (8192,32768):
        domain=f"wiki{size}"
        result[domain]=aggregate(Path("evidence/scale"),domain,("radial","flat","rank","adaptive"))
    write(Path("evidence/study.json"),result)
