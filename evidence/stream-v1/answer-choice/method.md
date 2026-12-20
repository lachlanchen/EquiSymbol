# How the visual reader chooses a writing operation

The [test design](protocol.md) predates the question screens. The [source ledger](sources.json) contains 12,288 regular training questions, 4,096 per action, and 96 [additional questions](instruction.tsv). The reader never sees the designation of a question as a training example or a test example. All ordinary questions used in the decision turn become an image before the trunk sees them.

For each normalized hidden vector x, let z = [x, 1]. A matrix E with three rows and two orthonormal columns has rows (2/√6, 0), (−1/√6, 1/√2) and (−1/√6, −1/√2). Learn W by minimizing the weighted squared distance between zW and the row of E for the requested action, plus the squared norm of the slopes. Use E(zW)ᵀ as three scores. These are decision scores, with no probability interpretation.

The projector EEᵀ subtracts the average of the three coordinates. For any three-output affine matrix B, choose W = BE. The three scores differ from zB by only their common average. Every pairwise difference, tie and argmax therefore survives this reparameterization. It also preserves the trained solution here. The normal matrix of weighted ridge is independent of the target and the right side is linear in the target. Since the unpenalized constant is observed with positive total weight, the normal matrix is invertible. Multiplying the one-hot targets by E multiplies the fitted coefficients by E as well. The program fits both systems separately and measures their discrepancies.

For a 2,048-wide representation that removes 2,049 of the 6,147 learned scalars in this decision. The base model still runs. The count excludes the fixed triangle and says nothing about the cost of image encoding. An automatic decision can add latency because the reader has to inspect the question before opening the appropriate writer.

## Evaluation

The [transfer questions](transfer.tsv) are authored probes, written separately from the instructional contrasts. For example, one question about water asks why ice expands, another asks to see a historical form, and a third requests a transcription beside a historical form. They specify operations. They contain no answer key for the model's language or glyphs.

Variant order in the frozen inline source is two bilingual mixed pairs, one typed transcription, and one pure quotation. This sequence defines the requested actions even though the input-only manifest omits answer addresses. Source ordering never enters the visual features. Other ordinary evaluation sets have one expected alphabet per source. The **ordinary** comparison omits the extra contrasts, and the **geometry** comparison replaces the shared activations with image geometry and intensity statistics. Identical requests on multiple pages count once in the primary analysis. The separate usage tables weight them by count, attaching each normalized request to its first occurrence. A failed visual intake is a miss for all choices.

These are decision measurements. A correct choice of writer can still be followed by errors in the title, reading, region selection, generation or stopping. The integrated interface records both the choice and the actual reply.
