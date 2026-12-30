# Reading the same screens on one CPU core

530 of 768 pictured questions received an exact answer with the line camera. The earlier camera gave 403. Each reader saw two questions in sequence about a passage shown in one of two screen layouts. Neither reader saw the underlying strings of the question or passage in this comparison. We reran the [published English test](../stream-camera/) from the original pictures with the same weights. The same inputs allow us to distinguish a change of device from a change of task.

[Design](protocol.md) · [Execution](english.json) · [Identity and location](seal-english.json) · [Scores and uncertainty](result-english.json)

| Reading condition | Completed | Exact | Exact with location | Both exact | F1 |
|---|---:|---:|---:|---:|---:|
| Regions | 766/768 | 403 | 384 | 118 | 65.19 |
| Lines | 766/768 | 530 | 515 | 185 | 77.17 |
| Lines with typed question | 766/768 | 527 | 510 | 183 | 76.84 |
| Lines with another page | 766/768 | 2 | — | 0 | 0.39 |
| Typed page and question | 384/384 | 273 | — | 101 | 78.91 |

The column *Both exact* counts sessions. The first four conditions each included 384 two-question sessions, the last 192. The location test also requires at least 80% precision and recall at the annotated nonspace character centres. We omit this location count where the page was displaced or supplied as text. Errors and unavailable answers count against accuracy. Only the typed control has a single layout per paragraph. All five conditions use the same trained 32-million-parameter question reader.

Over 10,000 paired resamples of articles and comments within each collection, the line camera gained 16.54 percentage points of exact accuracy (95% interval 13.41 to 19.79) and 11.98 F1 points (9.47 to 14.58). The material comes from public SQuADShifts passages rendered by a browser. The two printings change width, type, size and colour together. These scores describe the installed software on familiar evaluation material. A phone photograph or an unfamiliar script could produce different results.

## What changed between devices?

The earlier [application check](../stream-camera/delivery.json) encountered both serialization and reading differences. We compared serialized coordinates on both devices, verified packet and image bytes at shared addresses and scored the new replies directly. Of 3,456 turns across the five conditions, 3,423 had the same returned answer, marks, question, history and selected location. 3,208 also agreed on the observed page and the cuts into glyphs. These counts exclude floating-point probabilities.

Among the 768 line-camera questions with both inputs pictured, ten turns changed at least one delivery field and nine changed the returned reading. The CPU gave five more exact answers than the GPU in this condition. We found differences even with typed inputs. The evidence does not isolate the numerical operation that caused them.

Opening the readers took 5.62 seconds. The 1,728 sessions took another 3,124.7 seconds on one CPU core. The clock covers reading, production of both replies and storage of new packet bytes. Screen rendering and writing the final ledger were separate.

On the 384 sessions with intact pictured pages and questions, Lines took 225.77 seconds and Regions took 2,412.47 seconds, a factor of 10.69. The median two-question session took 0.477 and 5.739 seconds respectively in the wide layout, 0.567 and 6.171 seconds in the narrow layout. Opening the page alone took longer with Lines (96.51 versus 34.65 seconds in total). The saving came after the page was open. The readers shared a single archive. A packet already present needed no second write. It omits model loading and browser rendering. These observations come from one ordered pass on this CPU. The CPU reader passed its own criteria. The application also needs a live check with real questions.

To reproduce the device comparison with the two sets of private packets, see [the verification pass](../../../research/desktop_reading/emit.py) and [the serialized fields](../../../research/paired_type/delivery.py). The following check runs from the project root.

```python
import gzip, hashlib, json
from pathlib import Path
s = json.loads(Path("evidence/stream-v1/desktop-reading/seal-english.json").read_bytes())
p = Path(".local/stream-v1/desktop-reading/changes-english.jsonl.gz")
assert hashlib.sha256(p.read_bytes()).hexdigest() == s["files"][p.name]
with gzip.open(p) as f:
    changes = [r for r in map(json.loads, f) if r["arm"] == "stream"]
assert len(changes) == 48
assert sum(bool(r["answer"]) for r in changes) == 10
assert sum("answer" in r["answer"] for r in changes) == 9
```
