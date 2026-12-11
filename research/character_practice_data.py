"""Select and render a disjoint supervised paired curriculum and independent heads."""
from research import character_chat_data as original
from research import character_chat_refit as released
from research.character_practice_questions import QUESTIONS
from research.formation_views import FAMILY, rank
from research.public_qa_data import sha,write
from research.vision_bridge_data import read

OUT=released.OUT.with_name("character-reader-practice")
LOCAL=released.LOCAL.with_name("character-reader-practice")
WEIGHT=released.CHOICE.with_name("paired-character.safetensors")


def prepare():
    if (OUT/"reservation.json").exists():
        raise FileExistsError("The source selection is already frozen")
    prior=read(released.LOCAL/"roster.json")
    desk,pool=original.dictionary_pool(prior["fresh"]+prior["prior"])
    ordered=sorted(pool.values(),key=lambda r:rank("practice-held/"+FAMILY(r["head"])))
    held=ordered[:48]
    remaining=sorted(ordered[48:],key=lambda r:rank("practice-fit/"+FAMILY(r["head"])))
    single=[r for r in remaining if len(r["labels"])==1][:384]
    multiple=[r for r in remaining if len(r["labels"])>1][:384]
    assert len(multiple)==len(single)==384
    heads=[r for pair in zip(single,multiple,strict=True) for r in pair]
    fit_questions=sorted(set(original.TRAIN_Q+original.POSITIVE+released.EXPLANATIONS),key=rank)
    assert not set(fit_questions)&set(QUESTIONS+original.TEST_QUESTIONS+released.QUESTIONS)
    original.render_pages(held,desk,QUESTIONS)
    original.render_pages(heads,desk,fit_questions)
    examples=[]
    for row in heads:
        stages="、".join(row["labels"])
        answers=dict(full=f"「{row['semantic']}」表义，「{row['phonetic']}」表音。图中收录：{stages}。",
                     missing=f"图中没有《说文》释文，无法据此确定构形。图中收录：{stages}。")
        for view,answer in answers.items():
            examples.append(dict(head=row["head"],view=view,prompt=row["prompt"],path=row[view],answer=answer))
    assert len({FAMILY(r["head"]) for r in held+heads})==816
    write(LOCAL/"train.json",examples)
    write(LOCAL/"roster.json",dict(fresh=held,original=prior["original"]))
    write(OUT/"reservation.json",dict(eligible=len(pool),training_families=len(heads),train=sha(LOCAL/"train.json"),
        original_result=sha(released.OUT/"result.json"),roster=sha(LOCAL/"roster.json"),
        fit_rows=[dict(head=r["head"],view=r["view"],image=sha(r["path"])) for r in examples],
        held=[dict(head=r["head"],prompt=r["prompt"],full=sha(r["full"]),missing=sha(r["missing"])) for r in held],
        protocol=sha(OUT/"protocol.md"),source=sha(__file__)))
    print("Source seal",len(examples),len(held),flush=True)


if __name__=="__main__":
    prepare()
