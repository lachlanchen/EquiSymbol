"""Private lexical training data. Never distribute the per-record files from this script."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import re
import struct
import time
import unicodedata

import numpy as np
import orjson

from radial.stream_codec import StreamCodec,START,END
from research.stream_legend import ROOT,EVIDENCE,SHELF,ASSETS,ETYM,read,sha,write
from research.stream_filter import FastReject,content_key
from research.stream_line_data import database,partition,split,NATIVE,SCANS
from research.vision_paths import ilm_root

PROJECT=ilm_root()
HISTORIC=PROJECT/"artifacts/historical_glyph_splits_v1"
GRAPH=PROJECT/"artifacts/word_graph_v1/corpus.json"
REF=PROJECT/"references/evidence"
OBIMD=REF/"obimd_gap_data/train.sources.jsonl.gz"
LIB=ROOT/"library"
LANDING=ROOT/"documents/library"
REC=struct.Struct("<Q16sI")
REPORT=EVIDENCE/"documents/library.json"
HELD=Path(".local/public-qa-v1/character-clause-reading/held.json")
GLOSS=REF/"kaikki_chinese_senses/train.senses.jsonl.gz"
REQUESTS=REF/"word_graph_requests_v1/requests.json"


def clean(value):
    if not isinstance(value,str):
        return ""
    return " ".join(value.split())


def key(s):
    return unicodedata.normalize("NFKC",clean(s)).casefold()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def jsonl(path):
    with gzip.open(path,"rb") as f:
        for line in f:
            yield orjson.loads(line)


def records(name):
    return jsonl(ETYM/(name+".jsonl.gz"))


def tsv(name):
    with (ETYM/(name+".tsv")).open() as fp:
        yield from csv.DictReader(fp,delimiter="\t")


def together(values,sep=", "):
    if isinstance(values,str):
        return clean(values)
    return sep.join(dict.fromkeys(clean(v) for v in (values or []) if clean(v)))


class Families:
    def __init__(self):
        self.parent={}
        self.banned=set()

    def find(self,x):
        p=self.parent
        if x not in p:
            return x
        while x!=p[x]:
            p[x]=p[p[x]]
            x=p[x]
        return x

    def connect(self,x,y):
        if not x or not y:
            return
        a,b=self.find(x),self.find(y)
        if a==b:
            return
        a,b=sorted([a,b])
        self.parent[b]=a
        self.parent[a]=a

    def protect(self):
        for lang in ("en","zh"):
            for r in records("pictured_parts/"+lang):
                self.connect(key(r["word"]),key(r["family"]))
                if r["split"]!="train":
                    self.banned.add(key(r["word"]))
        for splitname in ("dev","test"):
            for r in jsonl(REF/"affix_definition_data"/(splitname+".sources.jsonl.gz")):
                self.banned.update([key(r["head"]),key(r["base"])])
        self.banned.update(key(r["head"]) for r in read(HELD))
        for r in read(GRAPH)["triples"]:
            if r["split"]!="train":
                self.banned.add(key(r["head"]))
        first={}
        for r in read(HISTORIC/"train.json"):
            w=key(r["char"])
            self.connect(w,first.setdefault(r["family_sha256"],w))
        for r in records("en/words"):
            for m in r.get("morphemes",[]):
                if m["kind"]=="base" and re.fullmatch("[A-Za-z]{2,}",m["form"]):
                    self.connect(key(r["word"]),key(m["form"]))
        self.banned.update(key(r["char"]) for r in read(HISTORIC/"development.json"))

    def assign(self,label):
        base=self.find(key(label))
        h=hashlib.blake2b(base.encode(),digest_size=16,person=b"equilib1").digest()
        return ("dev" if h[0]%64==0 else "test" if h[0]%64==1 else "fit"),h


def surface(field,value):
    return field+" "+value


def shelf(omit):
    """Read the original private shelf views. Preserve the status of reviewed text."""
    for book in NATIVE:
        with database(book) as conn:
            for h,body,loc in conn.execute("select head,body,locator from entry_plain order by id"):
                item=orjson.loads(loc)
                if partition(item["pages"])!="fit":
                    omit["book pages"]+=1
                    continue
                yield book,item,h,{"entry":body}
            if book.startswith("jin-"):
                for n,(h,parts,pages) in enumerate(conn.execute(
                         "select head,parts,pages from morphology order by rowid")):
                    pages=orjson.loads(pages)
                    if partition(pages)!="fit":
                        omit["morphology pages"]+=1
                        continue
                    yield book+"-parts",dict(i=n,pages=pages),h,{"parts":" + ".join(orjson.loads(parts))}
    for book in SCANS:
        with database(book) as conn:
            for page,box,text,score,checked in conn.execute(
                 "select page,box,text,confidence,spot_checked from ocr_reading order by page,box,text"):
                if split(page)!="fit" or (book,page)==("evolution-supplement",590):
                    omit["scan pages"]+=1
                    continue
                yield book,dict(page=page,box=orjson.loads(box),confidence=score,reviewed=checked),\
                      "",{"reviewed reading" if checked else "scan reading":text}
    with database("oracle-epub") as conn:
        for h,loc,body in conn.execute("select head,locator,body from text order by id"):
            yield "oracle-epub",loc,h,{"paragraph":body}


def english(omit):
    language={r["code"]:r["name"] for r in tsv("en/languages")}
    for i,r in enumerate(records("en/etymology_text_00"),1):
        text=r["text"]
        # Exclude flattened etymology-tree markup whenever a reliable prose
        # boundary is absent. Structured ancestry stays available separately.
        if "Etymology tree" in text:
            tail=text.split("Etymology tree")[-1]
            marker="\nEnglish "+r["word"]+"\n"
            if marker not in tail:
                omit["no prose boundary"]+=1
                continue
            text=tail.split(marker)[-1]
        yield "english-history",[i,r.get("etymology_number")],r["word"],{"origin":text}
    for i,r in enumerate(records("en/words"),1):
        fields={}
        parts=r.get("morphemes",[])
        if parts:
            fields["parts"]=together([p.get("form") for p in parts]," + ")
        if r.get("formation") and r.get("formation")!="none":
            fields["formation"]=r["formation"]
        for m in parts:
            if m["kind"] in ("base","prefix","suffix","root","infix"):
                fields.setdefault(m["kind"],m["form"])
        for u in r.get("ancestry",[]):
            lang=language.get(u.get("lang"))
            if u.get("term") and lang:
                fields.setdefault("source form",lang+" "+u["term"])
                fields.setdefault("source language",lang)
        for u in r.get("roots",[]):
            if u.get("root") and u.get("lang"):
                fields.setdefault("root form",language.get(u["lang"],u["lang"])+" "+u["root"])
        if fields:
            yield "english-formation",[i,r.get("etymology_number")],r["word"],fields
    for i,r in enumerate(records("en/affixes"),1):
        gl=together(r.get("glosses")," / ")
        if gl:
            yield "english-affix",i,r["form"],{"type":r["kind"],"meaning":gl}
    for i,r in enumerate(tsv("en/morphemes"),2):
        if clean(r["gloss"]):
            yield "morpheme",i,r["form"],{"type":r["kind"],"meaning":r["gloss"]}
    for i,r in enumerate(tsv("en/pie_roots"),2):
        words=[v.strip() for v in r["examples"].split(",") if v.strip()]
        if words:
            yield "root-family",i,r["root"],{"language":language.get(r["lang"],r["lang"]),
                                                 "examples":together(words[:12])}


def chinese(omit):
    for i,r in enumerate(records("zh/unihan"),1):
        radical=r.get("radical") or {}
        yield "unihan",i,r["char"],{"definition":r.get("definition_en"),
                "Mandarin":together(r.get("readings",{}).get("mandarin")),
                "Cantonese":together(r.get("readings",{}).get("cantonese")),
                "radical":radical.get("char"),"strokes":str(r.get("strokes",""))}
    for i,r in enumerate(records("zh/makemeahanzi"),1):
        yield "make-me-a-hanzi",i,r["char"],{"definition":r.get("definition_en"),
                "formation":r.get("formation"),"hint":r.get("hint"),"radical":r.get("radical"),
                "decomposition":r.get("decomposition"),"Mandarin":together(r.get("pinyin"))}
    for i,r in enumerate(records("zh/wiktionary_glyph_origin"),1):
        fields={}
        if r.get("texts"):
            fields["glyph origin"]=together(r["texts"]," / ")
        for a in r.get("analyses",[]):
            if a.get("formation"):
                fields.setdefault("formation",a["formation"])
            if a.get("formation_zh"):
                fields.setdefault("構形",a["formation_zh"])
            parts=[p.get("char") for p in a.get("components",[]) if isinstance(p,dict)]
            if parts:
                fields.setdefault("components",together(parts," + "))
        for k,y in r.get("readings",{}).items():
            fields[k.replace("_"," ")]=together(y)
        yield "glyph-origin",i,r["char"],fields
    for r in records("zh/shuowen"):
        yield "shuowen",r["id"],r["char"],{"說文":r["text"],"部首":r["radical"],
                "讀音":r.get("pinyin"),"反切":r.get("fanqie"),
                "聲符":together(r.get("phonetic")),"部件":together(r.get("components")," + ")}
    for r in records("zh/shuowen_duan_notes"):
        for j,t in enumerate(r["notes"]):
            if clean(t.get("note")):
                yield "duan",[r["id"],j],r["char"],{"經文":t.get("text"),"段注":t["note"]}
    for r in records("zh/usage_lexicon_extra"):
        yield "usage-extra",r["loc"],r["head"],{"meaning":r["gloss"]}
    for r in jsonl(GLOSS):
        for g,l in zip(r["candidates"],r["locators"],strict=True):
            yield "usage",l,r["head"],{"meaning":g}
    for i,r in enumerate(records("zh/phonetic_series"),1):
        values=[a.get("char") for a in r["members"]]
        yield "phonetic-series",i,r["phonetic"],{"phonetic family":together(values)}
    available={(r["piece"],r["group"]) for r in jsonl(OBIMD)}
    for r in records("zh/oracle_corpus"):
        for n,g in enumerate(r["groups"]):
            if (r["piece"],n) not in available:
                omit["unselected OBIMD groups"]+=1
                continue
            marks=[s.get("char") or "□" for s in g.get("signs",[])]
            if len(marks)>1 and marks.count("□")*2<len(marks):
                yield "oracle-reading",[r["piece"],n],"",{"釋文":"".join(marks)}
    for n,r in enumerate(tsv("zh/stages"),2):
        yield "stage",n,r["name_zh"],{"name":r["name_en"],"medium":r["medium"]}
    for n,r in enumerate(tsv("zh/lineage"),2):
        if r["store"]=="obimd":
            continue
        yield "lineage",n,r["char"],{"script":r["stage"].replace("_"," ")}


def private(omit):
    hist=read(HISTORIC/"report.json")
    assert hist["partitions"]["train"]["file_sha256"]==sha(HISTORIC/"train.json")
    for i,r in enumerate(read(HISTORIC/"train.json")):
        f=r["fields"]
        a={"traditional":f.get("traditional"),"simplified":f.get("simplified"),
           "older forms":f.get("older_forms"),"Mandarin":f.get("main_pronunciation"),
           "original meaning":clean(f.get("original_meaning")).removeprefix("Meaning "),
           "analysis":f.get("decomposition"),"notes":f.get("decomposition_notes")}
        available=Counter(g["stage"] for g in r["glyphs"] if "raster_index" in g)
        if available:
            a["pictured forms"]=together(k for k in ("oracle","bronze","seal","liushutong") if k in available)
        yield "hanziyuan",[i,r["entry_id"]],r["char"],a
    for i,r in enumerate(read(GRAPH)["triples"]):
        if r["split"]!="train":
            omit["graph protected"]+=1
            continue
        if r["target"].startswith("@ink/"):
            omit["addressed as raster"]+=1
            continue
        yield "graph-"+r["src"],i,r["head"],{r["rel"].replace("_"," "):r["target"]}


def attributes(fields):
    out={}
    for k,v in fields.items():
        x=clean(v)
        if x and x.lower().rstrip(".") not in {"not applicable","not exist","not exists","none","null","?","？"}:
            out[k]=x
    return out


def training_text(row):
    h,fields=row["head"],row["fields"]
    lines=[h] if h else []
    for attr,val in fields.items():
        if attr in ("paragraph","entry","origin","scan reading","reviewed reading","glyph origin"):
            lines.append(val)
        else:
            lines.append(surface(attr,val))
    return "\n".join(lines)


def pin_inputs():
    by_file={}
    manifest=read(ETYM/"MANIFEST.json")["files"]
    for f in ("en/words.jsonl.gz","en/etymology_text_00.jsonl.gz","en/languages.tsv","en/morphemes.tsv",
              "en/affixes.jsonl.gz","en/pie_roots.tsv","zh/lineage.tsv","zh/stages.tsv",
              "zh/makemeahanzi.jsonl.gz","zh/unihan.jsonl.gz","zh/shuowen.jsonl.gz",
              "zh/shuowen_duan_notes.jsonl.gz","zh/wiktionary_glyph_origin.jsonl.gz",
              "zh/phonetic_series.jsonl.gz","zh/usage_lexicon_extra.jsonl.gz","zh/oracle_corpus.jsonl.gz",
              "pictured_parts/en.jsonl.gz","pictured_parts/zh.jsonl.gz"):
        value=sha(ETYM/f)
        assert manifest[f]["sha256"]==value,f
        by_file[f]=value
    shelf=read(ETYM/"reference_shelf_counts.json")
    checks={}
    for b in (*NATIVE,*SCANS,"oracle-epub","new-oriental"):
        with database(b) as conn:
            meta=json.loads(conn.execute("select summary from receipt").fetchone()[0])
            assert meta["sha256"]==shelf[b]["sha256"]
            checks[b]=dict(file=meta["sha256"],shelf=sha(SHELF/(b+".sqlite3")))
    assert shelf["new-oriental"]["page_comparison"]["matched_pages"]==503
    for x in (REQUESTS,HELD,GRAPH,OBIMD,GLOSS,HISTORIC/"report.json",HISTORIC/"train.json",
              HISTORIC/"development.json",REF/"affix_definition_data/dev.sources.jsonl.gz",
              REF/"affix_definition_data/test.sources.jsonl.gz"):
        by_file[str(x.relative_to(PROJECT)) if x.is_absolute() else str(x)]=sha(x)
    return by_file,checks


def build():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    timer=time.monotonic()
    LIB.mkdir(exist_ok=True,parents=True)
    LANDING.mkdir(parents=True,exist_ok=True)
    sources,shelf_info=pin_inputs()
    print("sources",len(sources),len(shelf_info),flush=True)
    group=Families()
    group.protect()
    guard=FastReject()
    banned={key(r["text"]) for r in read(REQUESTS)["requests"] if r["split"]!="train"}
    codec=StreamCodec.load(ASSETS/"bytes.json")
    print("exclusions",len(group.banned),len(banned),flush=True)
    counts=defaultdict(Counter)
    distinct=defaultdict(set)
    docs=Counter()
    tokens=Counter()
    letters=Counter()
    omit=Counter()
    accepted=set()
    assigned={}
    order=hashlib.sha256()
    with ExitStack() as stack:
        handles={}
        for part in ("fit","dev","test"):
            file=stack.enter_context((LIB/(part+".jsonl.gz")).open("wb"))
            js=stack.enter_context(gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0,compresslevel=3))
            out,idx=(stack.enter_context((LANDING/(part+ext)).open("wb",buffering=2**20))
                         for ext in (".u16",".idx"))
            handles[part]=js,out,idx
        for pool in (shelf,private,chinese,english):
            for source,loc,h,f in pool(omit):
                head=clean(h)
                if head and key(head) in group.banned:
                    omit["established held heads"]+=1
                    continue
                fields=attributes(f)
                if not fields:
                    omit["missing surface"]+=1
                    continue
                label=head or source+"/"+str(loc["page"] if isinstance(loc,dict) else loc[0])
                part,fam=group.assign(label)
                r=dict(head=head,source=source,loc=loc,fields=fields,group=fam.hex())
                text=training_text(r)
                if "\ufffd" in text or len(text)>18000 or len(text)<2 or "\0" in text:
                    omit["unreadable or size"]+=1
                    continue
                ident=content_key(text)
                if ident in accepted:
                    omit["identical reading"]+=1
                    continue
                if any(key(t) in banned for t in [text,*fields.values()]):
                    omit["prior request"]+=1
                    continue
                reject=guard.check(text)
                if reject:
                    omit["overlap/"+reject]+=1
                    continue
                accepted.add(ident)
                if assigned.setdefault(fam,part)!=part:
                    raise AssertionError("Family crossed splits")
                values=codec.encode(text)
                if docs[part]%5000==0:
                    assert codec.decode(values)==text
                encoded=np.asarray([START,*values,END],dtype="<u2")
                js,out,idx=handles[part]
                js.write(orjson.dumps({**r,"id":ident.hex()},option=orjson.OPT_APPEND_NEWLINE))
                idx.write(REC.pack(tokens[part],ident,len(encoded)))
                out.write(encoded.tobytes())
                docs[part]+=1
                tokens[part]+=len(encoded)
                letters[part]+=len(text)
                counts[source][part]+=1
                order.update(ident)
                if head:
                    distinct[part].add(key(head))
                if docs["fit"]%100000==0:
                    print("fit",docs["fit"],tokens["fit"],round(time.monotonic()-timer,2),flush=True)
            print(pool.__name__,dict(docs),dict(tokens),flush=True)
    assert not (distinct["fit"]&distinct["test"] or distinct["fit"]&distinct["dev"] or distinct["test"]&distinct["dev"])
    evidence=dict(collection="library",code=sha(Path(__file__)),protocol=sha(EVIDENCE/"library-plan.md"),
        sources=sources,shelf=shelf_info,scan_status="Aggregated OCR, including separately reviewed readings",
        duplicates=["same-file Dou copy","New Oriental matched 503 Jin root pages"],
        removed=dict(omit),documents=dict(docs),tokens=dict(tokens),characters=dict(letters),
        distinct_heads={p:len(v) for p,v in distinct.items()},families=dict(Counter(assigned.values())),
        head_intersection=0,groups={b:dict(c) for b,c in counts.items()},ordered_keys=order.hexdigest(),
        codec=codec.sha,screen=sha(EVIDENCE/"language-reservation.json"),filter=sha("research/stream_filter.py"),
        files={p.name:sha(p) for p in sorted(LANDING.iterdir())},
        ledger={p.name:sha(p) for p in sorted(LIB.glob("*.jsonl.gz"))},seconds=time.monotonic()-timer)
    write(REPORT,evidence)
    print("closed",sha(REPORT),flush=True)


if __name__=="__main__":
    build()
