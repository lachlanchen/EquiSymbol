"""Fit the matching-article classifier on frozen multimodal states."""
import time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

from radial.vision_evidence import SPECIALIST, state_feature
from radial.vision_chat import VisionChat
from radial.vision_paired_reader import EARLIER
from research.chat_assets import checksum
from research.vision_data import WORK, atom
from research.vision_grounded_data import load
from research.vision_grounded_evaluation import picture
from research.vision_paired_data import MODEL, PRIVATE, PUBLIC, ROUTER
from research.vision_page_utility import PRIVATE as OLD, PUBLIC as OLD_PUBLIC


def fit():
    old = load(OLD_PUBLIC/"reservation.json")
    reservation = load(PUBLIC/"reservation.json")
    earlier = load(EARLIER)
    if checksum(SPECIALIST) != earlier["specialist"] or checksum(MODEL) != load(PUBLIC/"fit.json")["candidate"]:
        raise ValueError("Fitted weights differ")
    start = time.monotonic()
    chat = VisionChat("cuda",SPECIALIST)
    cache_path = OLD/"frozen-features.npz"
    data = {}
    def feature(prompt, key):
        return state_feature(chat,chat.inputs(prompt,picture(WORK/"images"/key,key))).astype(np.float64)
    with np.load(cache_path,allow_pickle=False) as cached:
        for name, new in (("fit","train"), ("calibration","calibration")):
            old_path, new_path = OLD/(name+".json"), PRIVATE/(new+".json")
            if checksum(old_path)!=old["files"][name] or checksum(new_path)!=reservation["files"][new]:
                raise ValueError("Original routing or reading source changed")
            originals = load(old_path)
            # The preceding fit's positive labels identify only exchanged article groups.
            articles = {r["group"] for r in originals if r["label"]==1}
            X = list(cached[name]); y = [int(r["group"] in articles and not r["label"]) for r in originals]
            assert len(X)==len(y)
            for i in (0,len(X)//2,len(X)-1):
                r=originals[i]
                if not np.array_equal(feature(r["prompt"],r["image"]),X[i]):
                    raise ValueError("Earlier source-state cache fails native replay")
            extra = load(new_path)
            for corpus in ("cmrc","drcd"):
                sample = [r for r in extra if r["corpus"]==corpus][:96]
                for r in sample:
                    q = r["questions"][0]["prompt"]
                    for key, label in ((r["image"],1),(r["donor"],0)):
                        X.append(feature(q,key))
                        y.append(label)
            data[name]=np.array(X),np.array(y)
    X,y=data["fit"]
    lr=LogisticRegression(C=20,class_weight="balanced",solver="liblinear",random_state=20261224,max_iter=1000).fit(X,y)
    cx,cy=data["calibration"]
    scores=lr.decision_function(cx)
    eligible=[t for t in np.append(np.unique(scores),np.nextafter(scores.max(),np.inf)) if not ((scores>=t)&(cy==0)).any()]
    threshold=max(eligible,key=lambda t:(((scores>=t)&(cy==1)).sum(),t))
    atom(ROUTER,dict(previous=checksum(EARLIER),reading=checksum(MODEL),coefficients=lr.coef_[0].tolist(),
                     bias=float(lr.intercept_[0]),threshold=float(threshold)))
    atom(PUBLIC/"gate.json",dict(weights=checksum(ROUTER),training=len(y),calibration=len(cy),cached_features=checksum(cache_path),
             seconds=time.monotonic()-start,correct_matches=int(((scores>=threshold)&(cy==1)).sum()),matches=int(cy.sum()),
             negative_switches=int(((scores>=threshold)&(cy==0)).sum())))
    print("Trained paired reading gate",load(PUBLIC/"gate.json"),flush=True)
