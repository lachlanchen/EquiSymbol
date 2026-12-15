# Open an illustrated collection with ILM

A question, the title selected from it, the source page and the resulting answer all use the same sequence of glyphs. Version 0.6.0 adds a learned subject selector and an optional trained correction to the writer's choice of pictures. A `Desk` can work with a mapping in memory, an iterable of title–page pairs, a path to a local collection manifest or a callable from a title picture to an entry. Document text, source pictures, a dictionary and the separate writing weights remain under the caller's control.

[Installation](../../../../../#install-from-source) · [Earlier visual alphabet](../) · [Verification plan](verification.md) · [Reproduction record](isolation.json)

## Select a subject

Install the `learn` extra for PyTorch. The following example opens a new document without fitting or loading a writer.

```python
from equisymbol.desk import Desk
from equisymbol import Pieces

q = (
    "Please show 山 with its pinyin and tone. Print a bronze inscription example, "
    "followed by a seal script example, and quote the entry for the origin in English."
)
desk = Desk({"山": "A new note about mountains."})
hit = desk.ask(q)
print(hit.status)                            # located
print(hit.subject == desk.stream("山").visual)
hit.save("mountain-visit")                   # a fresh directory

ids = desk.stream(q).projection.tokens()
again = desk.ask(Pieces.native(ids))
assert again.page == hit.page
empty = desk.with_pages({}).ask(q)
assert empty.status == "absent" and empty.answer is None
```

The question reader learned to select titles. The text in the mapping is supplied by the caller. Mapping a new title to a page does not teach the selector how to recognize it in a question. Equal visual keys cannot distinguish two conflicting entries.

## Keep the source pixels

```python
from pathlib import Path

photo = Path("question.png").read_bytes()
seen = desk.ask(photo, match=True)
print(seen.status, seen.observed == seen.subject)
seen.save("photo-visit")
```

With `match=True` the query keeps the photographic evidence and lets an optical reader propose printed forms at corresponding sites. The original crop is available as `observed`. The string of pictures used for lookup is `subject`. Leave matching off to keep the input as supplied. Text, token pieces, pictures and saved streams can also be passed in reading order as separate arguments.

## Generate and replay a reply

Supply the external writer and an actual illustrated entry in ILM page format. The result includes a machine-readable decision path. A picture copied from the page retains its source address. Only the optional rendering as text requires an interpretable spelling.

```python
from equisymbol import Folio

page = Folio.read(Path("entry.png").read_bytes())
reader = Desk({"山": page}, writer=Path("writer"))
answer = reader.ask(q)
if answer.answer is not None:
    answer.save("illustrated-reply")
    files = answer.bundle()[1]
    repeat = reader.ask(files["question.html"], pictures_only=True)
    assert repeat.answer.visual == answer.answer.visual
    assert repeat.answer.origin == answer.answer.origin
```

The writer can make up to 128 decisions. The optional `locate_only=True` ends a request after opening the document. `correct=False` restores the earlier emission policy. The output can be unfinished, wrong or a copy of unrelated text. An address can establish where a picture came from. It cannot establish that an explanation is true.

## Installation check

Two builds of `equisymbol_ilm-0.6.0-py3-none-any.whl` produced the same 27,413,979 bytes (SHA-256 `a795a1f219e35754e69793ce89b51f44fb2e12110c713de5c88d1ff43f2e510d`). Installation used 40,738,879 bytes across 253 files, excluding dependencies, collections and the external writer. On one CPU core the suite took 99.5 seconds with a 1.87 GB memory peak and zero swap.

The installed reader ran outside the project with network and project files denied. It matched the source build on the earlier interfaces and on a photographed question, a native token sequence, an absent title, a changed page and an illustrated request for 山. The last used an existing training page. The writer stopped after 96 decisions including 95 source lifts. Replaying the saved question without text projection preserved all answer pictures, addresses and the stop. This checks installation and interchange. It provides no new estimate of the writer's accuracy.
