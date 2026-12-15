# Learning a smaller visual alphabet from neighbouring shapes

The smaller optical reader scored higher on average than its teacher in all six typefaces tested. It uses **124,480 learned parameters** instead of 310,224 and stores **64 float32 values per key** instead of 128. It remains weak on highly cursive characters. This result concerns matching one measured image to an example in a gallery. The model cannot name a shape absent from that gallery.

## Which target helps?

Each training batch contains examples of 256 different characters. The teacher sees a canonical reference for each. The student sees a distorted impression from a second stream. Both form a matrix of similarities between rows. We remove the diagonal, normalize each row and train the student to reproduce the teacher's distribution over the other 255 images. The student also learns which reference belongs to each query through a symmetric retrieval loss. It never has to align a local stroke or a particular feature coordinate across scripts. Only the student is needed for reading.

[Predicting corresponding regions](../) had reduced transfer. [I-JEPA](https://arxiv.org/abs/2301.08243) motivates learning from targets in representation space. This experiment specifically tests [relational](https://arxiv.org/abs/1904.05068) and [similarity-preserving](https://arxiv.org/abs/1907.09682) distillation across impressions, with a controlled permutation of both axes. The teacher is frozen. There is no claim that a teacher loss by itself teaches language.

## Results

Each model used the same 12,288 batches per seed. Pairs drops the auxiliary by setting its weight to zero. Native takes targets from the corresponding 310,224-parameter teacher. Moved reassigns the same targets by a one-row rotation. Qwen takes its targets from the frozen optical part of Qwen3-VL-2B-Instruct. All three distillation conditions used the same temperature and loss coefficient. No language decoder contributes answers. These results compare these particular representations and settings.

| Typeface | Queries | Teacher | Pairs | Moved | Qwen target | Native target | Native minus teacher, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR PL Kaiti | 1,326 | 97.84% | 95.02% | 93.26% | 95.27% | 98.09% | −0.30 to 0.80 |
| Jason | 1,549 | 77.21% | 70.88% | 75.62% | 72.43% | 79.49% | 1.01 to 3.57 |
| Liu Jian Mao Cao | 1,326 | 11.34% | 9.05% | 5.96% | 9.05% | 11.56% | −0.80 to 1.23 |
| AR PL Mingti2L | 2,528 | 98.38% | 97.96% | 78.56% | 97.78% | 98.63% | −0.04 to 0.54 |
| HanaMinA | 6,572 | 96.65% | 96.77% | 54.55% | 96.46% | 97.93% | 1.02 to 1.55 |
| Noto Serif TC | 6,572 | 99.38% | 99.02% | 89.00% | 98.50% | 99.48% | −0.02 to 0.23 |

The first two panels repeat earlier checks. The last four were new to the comparison. The first four use 20,975 reference keys. The last two require matching previously unseen Extension A identities against 27,547 keys. The table gives top-one accuracy, averaged over seeds. We resampled identities 10,000 times within each panel while holding the three fitted seeds fixed. The intervals do not quantify training variation or adjust for a search across additional experiments.

The [registered comparison](protocol.md) required a positive lower interval endpoint against both Pairs and Moved on all four new faces. Native passed. Its gains over Pairs were 2.51, 0.67, 1.16 and 0.46 points in table order. It also passed the one-point noninferiority criterion against its larger teacher. Qwen did not pass its comparison. Moved did better than Pairs on Jason, so a misplaced auxiliary can still affect results favourably. All systems struggle on Liu. Even top five gave Native 1,026/3,978 on that face across all seeds, below the teacher's 1,043.

## Using the reader

```python
from equisymbol import ILM
from equisymbol.relations import alphabet

model = ILM()
reference = model.stream("明日月")
reader = alphabet(reference)
query = model.stream("月明").blind()
a = reader.align(query)
for i, hit in enumerate(a.hits):
    if hit is not None:
        print(hit.position, hit.score, hit.gap)
        original = a.original(i)
        proposed = a.candidate(i)
```

Replace the two example inputs with your own grouped images or unnamed tapes. An additional aligned tape supplies another impression in each column. All names are attached after retrieval and only when the caller has supplied them. A nearest address can be wrong when no appropriate key is present. Inspect the original before using any replacement. The illustrative input above checks the interface, with the same print face on both sides.

The public interface uses [seed 604223](../../../../../models/glyph-stream/impressions/relations/604223-native.safetensors), chosen by order. Its top-one counts in table order were 1,306, 1,252, 154, 2,491, 6,436 and 6,539. The [code](../../../../../equisymbol/relations.py) accepts another local checkpoint by path and SHA-256. Training uses [relation targets](../../../../../radial/ilm/relations.py). A [general index](../../../../../radial/ilm/compact_lookup.py) also accepts a user's frozen, normalized encoder of a different width.

## Cost and checks

A terminal file takes 503,136 bytes. The 124,480 trainable values and 550 stored buffer elements occupy 500,144 bytes before container overhead. Folding normalization leaves 124,208 parameters. The two float32 galleries take 5,369,600 and 7,052,032 bytes before their original pictures, visibility masks and provenance. The 12 serial fits used 147,456 updates and 37,748,736 paired presentations. They took 801.8 seconds across the recorded workers on one RTX 4090 D, with cumulative board readings increasing 97.87 kJ over the measured intervals. [Teacher extraction](teachers.json) took a separate 11.88 s and 1.46 kJ. These figures exclude earlier training of the teachers and host energy.

[Preparation](preparation.json), [fit records](fits/), [sealed predictions](freeze.json) and [scores](result.json) bind the originals. A [second execution](verification.json) regenerated 711,300 embeddings, recomputed all 7,548,278,145 inner products through a separate search, reproduced 298,095 sets of five leading addresses and scores, and recomputed the 48 paired intervals. [Serving](serving/) measures the separate cost of assigning addresses.
