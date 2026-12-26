"""One local model. Ask every selected question without passing the key table."""

import sys
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from equisymbol import language, passage, paired_reader as learned
from equisymbol.visual_dialogue import answer_extent as extent, prompt
from research.page_budget.study import electricity
from research.train_stream_corpus import energy
from research.whole_passage import study as fit
from research.novel_pages.reserve import printed
from . import study as s
from .study import c

PARTS = s.W / "chunks"
PACK = ("answer.eqg", "decisions.eqg", "answer.png")
MENU = Path("ilm-passage-files.txt")


def roles(chosen):
    if chosen not in s.ARMS[1:]:
        raise ValueError("No valid transfer decision")
    return tuple(dict.fromkeys(["original", "plane", chosen]))


def queries(pages, chosen):
    for n, page in enumerate(pages):
        assert page["index"] == n
        for j, p in enumerate(page["prompts"]):
            source = dict(i=n, id=page["id"], genre=page["genre"], q=j)
            variants = [dict(arm="text", view="normal", face="typed")]
            for face in passage.STYLES:
                variants += [
                    dict(arm=k, view="normal", face=face) for k in roles(chosen)
                ]
                variants += [
                    dict(arm=chosen, view=kind, face=face) for kind in s.VIEWS[1:]
                ]
            # Rotate which implementation encounters a new page and question first.
            offset = (n * 2 + j) % len(variants)
            for v in variants[offset:] + variants[:offset]:
                yield source | v


def command(doc, idx):
    return (
        "資料："
        + doc["passage"]
        + "\n問題："
        + doc["prompts"][idx]["question"]
        + "\n回答：\n"
        + extent.WHOLE
    )


def address(plan):
    return f'{plan["i"]:03d}/{plan["q"]}/{plan["arm"]}/{plan["face"]}/{plan["view"]}'


@torch.inference_mode()
def typed(reader, page, idx, decoder):
    tok = reader.proc.tokenizer
    ids = list(prompt.script(tok, [command(page, idx)], []))
    inputs = torch.tensor([ids], device="cuda", dtype=torch.long)
    mask = torch.ones_like(inputs)
    result = reader.net.generate(
        input_ids=inputs,
        attention_mask=mask,
        do_sample=False,
        num_beams=1,
        max_new_tokens=128,
        use_cache=True,
        return_dict_in_generate=False,
    )
    raw = result[0].tolist()
    assert raw[: len(ids)] == ids
    new = raw[len(ids) :]
    ended = new[-1] in decoder
    body = new[:-1] if ended else new
    assert 0 < len(new) <= 128 and not set(body).intersection(decoder)
    text = tok.decode(
        body, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return dict(
        answer=text,
        stop="eos" if ended else "cap",
        steps=len(new),
        ids=new,
        input_ids=ids,
        positions=len(ids),
        clear=bool(text.strip()) and "\ufffd" not in text,
        size=len(text),
    )


def visible(model, course, doc, run):
    q = doc["prompts"][run["q"]]
    page = printed(doc["passage"], q["question"], run["face"], run["view"])
    # All three views enter through the physical detector. The typed control
    # alone receives the document's underlying Unicode.
    if run["arm"] == course.name:
        reply = course.read(model, page)
    else:
        reply = passage.read(model, page, arm=run["arm"])
    r = reply.report
    assert (r["writer"], r["instruction"], r["limit"]) == (
        run["arm"],
        extent.WHOLE,
        128,
    )
    assert [r["sheet"], r["shown"]] == q["hashes"][run["face"]][run["view"]]
    plain = reply.text or ""
    clear = bool(
        plain.strip()
        and "\ufffd" not in plain
        and not reply.packet.unidentified
        and not reply.packet.corrections
        and plain == "".join(reply.packet.characters)
        and len(plain) == len(reply.glyphs)
    )
    return dict(
        answer=reply.text,
        stop=reply.stop,
        steps=len(r["feedback"]),
        positions=r["positions"],
        clear=clear,
        size=len(reply.glyphs),
        report={k: v for k, v in r.items() if k not in ("system", "files")},
        files={k: r["files"][k] for k in PACK},
    ), reply.files


def run(model, course, pages, requests, reader, decoder, z):
    calls = []
    for k in requests:
        torch.cuda.synchronize()
        started = perf_counter()
        if k["arm"] == "text":
            result = typed(reader, pages[k["i"]], k["q"], decoder)
            files = None
        else:
            result, files = visible(model, course, pages[k["i"]], k)
        torch.cuda.synchronize()
        seconds = perf_counter() - started
        if files is not None:
            for key in PACK:
                z.writestr(address(k) + "/" + key, files[key])
        calls.append(dict(k, seconds=seconds, **result))
    return calls


def restore_sample(dest, tag, seq):
    m = c.read(dest / "ready.json")
    assert m["stamp"] == tag and m["count"] == len(seq)
    rows = list(c.consume(dest / "calls.gz", m["rows"]))
    assert all(
        all(x[key] == v for key, v in target.items())
        for x, target in zip(rows, seq, strict=True)
    )
    c.check(dest / "pictures.zip", m["pictures"])
    return m, rows


def main(proof, selection):
    tick = s.begin("reading", True)
    a = s.read("reproduction", proof)
    assert a["paired"] and a["verified"]
    inputs = s.read("reservation", a["reservation"])
    pages = list(c.consume(s.PAGES, inputs["files"][s.PAGES.name]))
    assert (
        len(pages) == inputs["documents"] == a["documents"] and 16 <= len(pages) <= 96
    )
    version = learned.Selection.load(selection)
    checkpoints = [fit.path(k) for k in ("fit", "sealed", "result", "recount")]
    if version.state is not None:
        checkpoints.append(learned.WEIGHTS / (version.name + ".safetensors"))
    bind = a["bindings"] | s.bind(
        s.path("reproduction"),
        s.R / "write.py",
        "equisymbol/paired_reader.py",
        "research/page_budget/study.py",
        "research/train_stream_corpus.py",
        MENU,
        *checkpoints,
        *(Path(k[1:]) for k in MENU.read_text().splitlines()),
    )
    plan = list(queries(pages, version.name))
    assert len({address(k) for k in plan}) == len(plan)
    first = energy([0])
    t = perf_counter()
    PARTS.mkdir(exist_ok=True, mode=0o700)
    summaries = []
    elapsed = []
    reused = []
    with language.open_model() as model:
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.cuda.synchronize()
        load = perf_counter() - t
        reader = model._writers.app._gate.base
        net = reader.net
        token = net.generation_config.eos_token_id
        decoder = sorted(token if isinstance(token, list) else [token])
        ids = learned.reading_recipes.identity(model._writers.app, "original")
        seen = c.digest(
            c.orjson.dumps(
                [bind, selection, decoder, plan], option=c.orjson.OPT_SORT_KEYS
            )
        )
        for j in range(0, len(plan), s.BLOCK):
            dest = PARTS / f"{j:05d}"
            sample = plan[j : j + s.BLOCK]
            if dest.exists():
                reused.append(j)
            else:
                with TemporaryDirectory(dir=PARTS) as tmp:
                    block = Path(tmp) / "work"
                    block.mkdir()
                    with ZipFile(
                        block / "pictures.zip",
                        "x",
                        compression=ZIP_DEFLATED,
                        compresslevel=2,
                    ) as zipout:
                        rows = run(
                            model, version, pages, sample, reader, decoder, zipout
                        )
                    assert (
                        learned.reading_recipes.identity(model._writers.app, "original")
                        == ids
                    )
                    c.save(
                        block / "ready.json",
                        dict(
                            stamp=seen,
                            count=len(rows),
                            start=j,
                            rows=c.rows(block / "calls.gz", rows),
                            pictures=c.sha(block / "pictures.zip"),
                        ),
                    )
                    block.rename(dest)
            meta, rows = restore_sample(dest, seen, sample)
            assert meta["start"] == j
            summaries.append(meta)
            elapsed.extend(v["seconds"] for v in rows)
            if (j + len(sample)) % 128 == 0 or j + len(sample) == len(plan):
                print(j + len(sample), len(plan), round(sum(elapsed), 1), flush=True)
        torch.cuda.synchronize()
        gpu = dict(
            name=torch.cuda.get_device_name(),
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            parameters=sum(p.numel() for p in net.parameters()),
        )
    end = energy([0])
    assert not list(PARTS.glob("tmp*"))
    s.publish(
        "reading",
        tick,
        bind,
        selection=selection,
        chosen=version.name,
        weights=version.digest,
        source=proof,
        parts=summaries,
        recursive=seen,
        documents=len(pages),
        calls=len(plan),
        reused=reused,
        decoder=decoder,
        load_s=load,
        warm_s=sum(elapsed),
        gpu=gpu,
        samples=[first, end],
        board_j=electricity(first, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
