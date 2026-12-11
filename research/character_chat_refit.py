"""Calibrate the bilingual intent classifier on the existing training bank."""
import argparse
import json
import sqlite3

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from radial.formation_intent import FormationChoice, terms
from research import character_chat_data as old
from research.character_chat_prompts import QUESTIONS, UNRELATED
from research.long_vision_data import DB
from research.public_qa_data import sha, write
from research.vision_bridge_data import read

OUT = old.OUT.with_name("character-chat-v2")
LOCAL = old.LOCAL.with_name("character-chat-v2")
CHOICE = old.CHOICE.with_name("word-aware-character-request.json")

EXPLANATIONS = (
    "What does the dictionary say about the origin of this glyph?",
    "Explain the etymology of the headword using the visible source.",
    "Trace the evolution of the written form of this Chinese character.",
    "Which element represents sound? Which element indicates meaning?",
    "Tell me about the old script forms and how the headword was formed.",
    "Does this entry identify a phonetic element or describe a pictograph?",
    "Is the structure of this glyph explained on the page?",
    "Explain the character formation using the evidence in the dictionary.",
    "How do the pictorial and phonetic elements contribute to the written character?",
    "这里记载的造字根据是什么？两个部件起了什么作用？",
    "请据所附的字典条目，解释该字的字源与历代写法。",
    "从图中能知道这字是如何演变的吗？它的本义和读音怎样反映在字形中？",
)
OTHER_TASKS = (
    "Give the pronunciation in Mandarin.", "How many words fit on a line?",
    "What is the definition of this headword?", "List the colours in the illustration.",
    "Translate the book title into German.", "Describe the background of the image.",
    "Count the strokes in the character.", "Summarize the story of this fictional character.",
    "What is the meaning of the English word 'sound'?",
    "Rank the following words by length.", "Translate my last question for a bilingual audience.",
    "How do I pronounce the highlighted character?", "Read the name of the publisher.",
    "图中一共有多少字？", "这行标注的拼音怎么念？", "这个词用英文怎么说？",
    "请描述照片的边框。", "明天的安排有哪些？", "算出这两笔金额之差。",
)


def fit():
    source = read(OUT/"source-reservation.json")
    assert source["roster"] == sha(LOCAL/"roster.json")
    positives = sorted(set(old.TRAIN_Q) | set(old.POSITIVE) | set(EXPLANATIONS))
    natural = read(old.PRIVATE/"train.json")
    negatives = {r["prompt"] for r in natural if not r["source"].startswith("desk-")}
    for rows in old.sources("calibration").values():
        for r in rows:
            negatives.update(r.get("questions",[r.get("question","")]))
    negatives.update(old.NEGATIVE + OTHER_TASKS)
    with sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True) as db:
        for domain, stride, limit in (("dialogue",31,2200),("cmrc",23,600),("translation",1103,512)):
            count = db.execute("select count(*) from samples where domain=?",(domain,)).fetchone()[0]
            for i in range(min(limit,count)):
                payload = db.execute("select payload from samples where domain=? and idx=?",
                                     (domain,(i*stride)%count)).fetchone()
                r = json.loads(payload[0])
                if domain != "translation":
                    negatives.add(r["prompt"].split("\n")[0][:300])
                else:
                    patterns = ("Translate to Chinese: "+r["en"],"How would you say this in English? "+r["zh"],
                                "请译成中文："+r["en"],"把下文翻译为英语："+r["zh"])
                    negatives.add(patterns[i%4])
    negatives.discard("")
    assert not (set(QUESTIONS + UNRELATED + old.DISTRACTIONS + old.TEST_QUESTIONS) &
                (negatives | set(positives))) and not (set(positives) & negatives)
    negatives = sorted(negatives, key=lambda q:old.rank("intent-ordinary/"+q))
    calibration = negatives[::5]
    training = [q for i,q in enumerate(negatives) if i%5]
    vec = TfidfVectorizer(analyzer=terms,sublinear_tf=True,min_df=1)
    x=vec.fit_transform(positives+training)
    model=LogisticRegression(solver="liblinear",class_weight="balanced",C=4,random_state=612120)
    model.fit(x,[1]*len(positives)+[0]*len(training))
    margins=model.decision_function(vec.transform(calibration))
    threshold=max(0.,float(model.intercept_[0]),float(np.quantile(margins,.99)))
    state=dict(layout=read(old.CHOICE)["layout"],bias=float(model.intercept_[0]),threshold=threshold,
               terms={term:[float(vec.idf_[j]),float(model.coef_[0,j])] for term,j in vec.vocabulary_.items()})
    # Validate the sparse serving score on every training and calibration question.
    law=FormationChoice(state)
    questions=positives+training+calibration
    scores=model.decision_function(vec.transform(questions))-threshold
    assert np.max(np.abs(scores-[law.intent_margin(q) for q in questions]))<1e-10
    write(CHOICE,state)
    parent=read(old.OUT/"fit.json")
    fit=dict(**{k:parent[k] for k in ("bridge","specialist","strength")}, choice=sha(CHOICE),
        previous_choice=sha(old.CHOICE),positive=len(positives),negative=len(training),calibration=len(calibration),
        calibration_active=int(sum(margins>threshold)),threshold=threshold,vocabulary=len(state["terms"]),
        positive_training_active=int(sum(scores[:len(positives)]>0)), protocol=sha(OUT/"protocol.md"),
        source_reservation=sha(OUT/"source-reservation.json"),raw_training_manifest=sha(DB.with_name("data.json")))
    write(OUT/"fit.json",fit)
    write(OUT/"reservation.json",dict(**source,fit=sha(OUT/"fit.json")))
    print(fit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("reserve","fit"))
    if parser.parse_args().action=="reserve":
        old.prepare(OUT,LOCAL,QUESTIONS,read(old.LOCAL/"roster.json")["fresh"])
    else:
        fit()
