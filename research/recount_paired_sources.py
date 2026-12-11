"""Independently verify every registered pair against its two original human annotations."""
from collections import Counter
from itertools import combinations

from research.chat_assets import checksum
from research.vision_data import WORK, atom
from research.vision_grounded_data import load
from research.vision_paired_data import FILES, PRIVATE, PUBLIC
from research.vision_paths import ilm_root


def main():
    from research.score_paired_reading import literal
    root=ilm_root()/"data/raw"
    spec=load(PUBLIC/"reservation.json")
    splits={}
    inventories={}
    for name in ("train","calibration","test"):
        path=PRIVATE/(name+".json")
        if checksum(path)!=spec["files"][name]:
            raise ValueError("Changed source ledger")
        data=load(path)
        ids=set()
        titles=set()
        passages=set()
        questions=set()
        images=set()
        counts=Counter()
        stripped_sibling_overlap=0
        for corpus,files in FILES.items():
            original=root/files[int(name=="test")]
            assert checksum(original)==spec["sources"][files[int(name=="test")]]
            mapping={q["id"]:(a["title"],p,q) for a in load(original)["data"] for p in a["paragraphs"] for q in p["qas"]}
            articles=[r for r in data if r["corpus"]==corpus]
            by_image={r["image"]:mapping[r["questions"][0]["id"]][1]["context"] for r in articles}
            for r in articles:
                assert checksum(WORK/"images"/r["image"])==r["image"]
                pair=[]
                for question in r["questions"]:
                    title,para,q=mapping[question["id"]]
                    assert q["question"]==question["prompt"] and para["id"]==r["paragraph"]
                    surfaces={a["text"] for a in q["answers"] if
                              para["context"][a["answer_start"]:a["answer_start"]+len(a["text"])]==a["text"]}
                    assert set(question["answers"])<=surfaces
                    keys=[literal(a) for a in question["answers"]]
                    assert all(keys) and all(x not in literal(by_image[r["donor"]]) for x in keys)
                    pair.append(keys)
                    assert q["id"] not in ids
                    ids.add(q["id"])
                    questions.add(literal(q["question"]))
                assert len(pair)==2
                stripped_sibling_overlap+=int(any(a in b or b in a for a in pair[0] for b in pair[1]))
                counts[corpus]+=1
                titles.add(literal(title))
                passages.add(literal(para["context"]))
                images.add(r["image"])
        inventories[name]=dict(titles=titles,passages=passages,questions=questions,images=images)
        splits[name]=dict(pages=counts,question_ids=len(ids),unique_images=len(images),normalized_questions=len(questions),
                          punctuation_stripped_sibling_overlap=stripped_sibling_overlap)
    overlaps={}
    for a,b in combinations(inventories,2):
        overlaps[a+"/"+b]={k:len(v & inventories[b][k]) for k,v in inventories[a].items()}
    atom(PUBLIC/"source-recount.json",dict(splits=splits,overlaps=overlaps,reservation=checksum(PUBLIC/"reservation.json")))
    print(splits,overlaps)


if __name__=="__main__":
    main()
