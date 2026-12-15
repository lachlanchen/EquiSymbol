# Comparing four continuations of the same interval reader

One RTX 4090 D trained the four models in sequence. Each run used the same 4,422,631 presentations in two passes, 208,546,036 active input positions before corruption and 21,856 optimizer updates. Row order and random generator state checks agree at both pass boundaries. All four runs generated identical counts of prescribed edits. Clean and Guide discarded the edits. Damage and Transport applied them. Of 9,386,424 replacement attempts, 8,875,998 changed a training feature. Insertion added 3,579,414 cells. We never inserted anything at inference.

| Training | Wall s | Board kJ | Insertion loss | Rehearsal loss |
| --- | ---: | ---: | ---: | ---: |
| [Clean](clean.json) | 282.35 | 39.80 | 0.0743 | 0.0181 |
| [Guide](guide.json) | 339.56 | 51.74 | 0.0871 | 0.0155 |
| [Damage](damage.json) | 269.03 | 40.80 | 0.4315 | 0.2282 |
| [Transport](transport.json) | 339.55 | 53.40 | 0.5153 | 0.2695 |

The last two columns give mean supervised losses per presentation in nats during the second pass, separately for the [insertion task](../../../../../../../illustrated/referents/insertion/) and the interleaved historical tasks. These values involve different input distributions across the two pairs. They do not determine which trained model can read a photographed question.

The teacher and auxiliary loss in Guide and Transport were used only for fitting. Each final reader has 329,522 parameters and occupies 1,323,640 bytes in single precision. Each is restored and compared to the in-memory tensors before release. A complete application also needs the front end and, for an illustrated reply, a collection and writer. The checkpoints and training inputs remain on the research host. Each receipt records the SHA-256 of the final checkpoint and all code pins used by the trainer.

The maximum allocated device memory in each run was 4,008,464,384 bytes. The cumulative energy meter covers the whole physical board between the two logged samples, including concurrent board activity. It excludes host power and does not bracket every second of the enclosing process. No swap was used by the training services.

[Protocol](protocol.md) · [Loss and injection](../../../../../../../../../research/line_binding/transport.py) · [Fitting code](../../../../../../../../../research/line_binding/train.py)
