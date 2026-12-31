# A smaller installation of the same reader

The [English follow-up reader](../turn-memory/) and the [reader with evidence](../marked-evidence/) can open a page directly from their final states. Each needs about **138 MB of model files**. The former construction read about 339 MB because it restored earlier versions of the network on the way to the final one. The [application](../../../equisymbol/follow_page.py) now uses the direct constructor for both. Existing model files and original measurements are preserved.

| One CPU | English, original → direct | Cited, original → direct |
|---|---:|---:|
| Asset bytes | 339,086,990 → 137,915,016 | 339,088,946 → 137,916,986 |
| Median peak of fresh processes, KiB | 1,150,752 → 1,060,076 | 1,146,644 → 1,050,744 |
| Median seconds through process exit | 7.12 → 6.29 | 5.86 → 5.90 |
| First 75 warm calls, s | 71.68 → 69.51 | 73.47 → 70.55 |
| Further 512 calls, s | 904.49 → 935.00 | 944.14 → 921.93 |

The timings give no consistent advantage to either construction. Each has 24,352,514 active parameters, including 22,639,869 in the reader, 908,352 optical parameters, 671,813 in the camera and 132,480 in the projection. Asset counts exclude the Python environment and source. Peak process usage includes the interpreter and runtime.

The [paired comparison](protocol.md) checked all active tensors, three fresh starts per construction and the full answers and saved files in **587 calls per reader**. Both comparisons were exact and neither produced an error. The set includes two-turn requests on authentic passages in two printings, with the questions reversed, photographed and paired with another page. Two unknown marks in the round trip retained their pixels. A damaged manifest and a missing asset were both rejected. These checks measure preservation of behavior, including incorrect answers. They add no task accuracy observations.

To reproduce the existing example with the installed command, use an unused output directory.

```sh
sample=evidence/stream-v1/marked-evidence/example
ilm-study --network cited --page "$sample/page.eqg" \
  --read "$sample/001/question.eqg" --ask "How many company keys were there?" \
  --out read-cited
```

The first answer is 147 and the next is 51. Each delivery includes the answer strip and evidence. The fresh public command reproduced the saved packets for both readers. The example asks about the supplied page.

- English [inventory](english-build.json), [index](english.json) and [comparison](english-verify.json)
- Cited [inventory](cited-build.json), [index](cited.json) and [comparison](cited-verify.json)
- [Constructor](../../../equisymbol/direct_reader.py) and [isolated replay](../../../research/direct_reader/verify.py)

Isolated launch initially exposed two missing Python dependencies, the inherited writer's atlas and eight paths to prior answer strips. The replay restores those dependencies and counts aliased files once. No missing dependency was replaced by a generated answer.
