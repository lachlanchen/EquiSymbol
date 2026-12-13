# Writing with the original historical forms

Given a modern Chinese character and a question about two specified periods, a small trained writer returned the right spelling, Mandarin pronunciation and both **original drawings in order** on 128 of 128 typed requests. Given an early drawing instead of the name, it succeeded on 87 of 128. The earlier assistant scored zero on this joint outcome. Each item had a reference entry. These are structured requests across new editorial families, with the answer facts available by lookup. They do not establish unrestricted conversation, historical scholarship or recognition of a previously undocumented script.

## What the model does

One frozen, independently pretrained [79.5M language model](../assistant/) with a trainable adapter first writes the headword to consult. It sees a question, and for attached sources the camera's transcription. It then reads the question and whatever entry that lookup returned, with the actual pictures at positions on the page. There is one attempt. The [writer](../../../radial/stream_illustrated_writer.py) predicts words and picture addresses autoregressively. Selected images feed back into later steps. The visible result comes from decoding the joint glyph stream. A picture can have no associated Unicode character.

The library supplies at most one drawing per dated stage for the requested head. Moving each caption and picture together changes the slot numbers. The model gets no stage-to-output map. Both the [ordinary](ordinary.json) and [pointer](pointer.json) variants use picture positions. The latter adds a learned distribution over text positions for spelling. It had the lower [development loss](choice.json) and was selected before evaluation. Neither model uses Qwen.

## What counted

The [plan](plan.md) reserved two sets of 64 families and another 128 for future work. Items alternate between English and Chinese. The second set changes both the wording and requested order. A further condition includes the head directly in the question. The same families recur across columns of input within each set. The illustrated entries were excluded from this adaptation. Earlier training could have seen the identity or facts. All questions in the main test are generated from a small number of templates.

| Request | Camera | Original | Ordinary | Pointer | Pointer plus evidence | Includes a construction field |
|---|---:|---:|---:|---:|---:|---:|
| Standard, typed | 64 | 0 | 64 | 64 | 60/63 | 53/56 |
| Standard, drawing | 43 | 0 | 43 | 43 | 40/63 | 37/56 |
| Changed, typed | 64 | 0 | 64 | 64 | 60/61 | 50/51 |
| Changed, drawing | 44 | 0 | 44 | 44 | 41/61 | 35/51 |
| Changed, direct question | — | 0 | 64 | 64 | 61/61 | 51/51 |

The first four numerical columns have 64 trials each. Camera accuracy concerns the supplied head alone. Each writer needs natural termination, valid UTF-8, the modern head, an attested pronunciation and exactly the two requested pictures with identical pixels in the correct order. The [independent recount](recount.json) also finds the head and pinyin on the first line of every such success. The last two columns additionally require the correct lookup, the complete wording of a relevant field and its source number. Denominators are entries with a qualifying field. A memory hint qualifies only for the first of these two columns. The field test allows other text in the response. Even a literal match may give a poor explanation.

Both writers met all the planned thresholds. Against the original, the pointer writer gained 67.2 percentage points on drawings with standard wording (paired 95% interval 54.7 to 78.1) and 68.8 with changed wording (56.3 to 79.7). In both drawing sets, joint success coincided item by item with a correct camera reading. All three typed or direct differences were 64 gains in 64 trials, so empirical resampling has no spread. This is a sample limit. The [full comparisons](result.json) do not support a benefit of the additional copy head. On typed requests its grounded difference from ordinary had intervals of −4.69 to +4.69 points and −4.69 to 0. Rotating the illustrated page preserved every primary outcome. It restored a qualifying citation in one changed family under both the typed and drawing inputs.

Among the first four examples of each condition, the drawing of 屈 was read as 卫. Correctly citing the returned page still produced a wrong answer. In the pointer run both the typed input for 虫 and its early drawing produced the name, tone and pictures but a dictionary meaning in place of the requested origin. For 孝 the English direct request, separate head and original drawing all led to the source description and images. Unconstrained questions remain harder. In a separate browser check the question about 水 prompted a lookup of 水字 and an ungrounded reply. These post-study examples carry no new accuracy credit.

## Reproduction and cost

[Preparation](exercises.json) and [replay](replay.json) cover 93,450 exercises. Both fits made 17,526 updates on one RTX 4090 D. Ordinary trained 1,234,177 parameters in 1,160 s with 4.08 GB peak allocated. Pointer trained 1,357,698 in 1,219 s with 4.12 GB peak. These are incremental costs over the shared language and optical systems. The [indexed library](../shelf/) and its images also occupy storage. On the 320 main pointer requests, camera work took 4.19 s, titles 11.18 s and answers 401.43 s on the GPU. The moved layout took another 394.10 s. Both [unchanged](answers-original.json) and trained [ordinary](answers-ordinary.json) and [pointer](answers-pointer.json) outputs were [sealed](freeze.json) before grading.

The preflight initially counted ten columns as rows. It was fixed before fitting and the [preflight](preflight.json) and [production bridge](bridge.json) passed. The registered scorer later stopped on the first item because an availability diagnostic unpacked three fields into two. A [checked runner](../../../research/grade_stream_illustrated_metadata.py) fixes that unpacking while retaining the original scorer and frozen outputs. An [independent pass](../../../research/replay_stream_illustrated.py) agrees on all 1,600 condition records, including unchanged controls for layouts without a second image, and 125 paired contrasts. Private materials, full replies and images stay with their source files.

On a workstation with the local release and library installed, run the [command](../../../radial/stream_reference.py) in a new output directory.

```sh
python -m radial.stream_reference --choice a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9 \
  --text 山 'How is it pronounced? Show the oracle bone and bronze forms, then explain the origin.' \
  --out /tmp/mountain-example
```

Inspect `answer.eqg` before text projection. The record lists the spelling request, source, image occurrences, output positions and checksums. The CLI never fills in a missing response.
