# Read a drawing back into a smaller writer

The [larger writer](../../browser/) can continue an edited visual answer, but requires a second network to assign a letter to a new 16 by 16 drawing. The [reciprocal study](../design.md) gives the smaller writer its own classifier. Test whether a glyph can still bypass the letter alphabet completely. Preserve the existing reader and writer even if both new networks qualify.

## Route

Expose both small networks separately with the same inputs and decoding limits. Accept mixed text, individual drawings, automatic segmentation, unlabelled frames, saved sheets and symbol packets. Text can arrive as native IDs, Qwen content IDs or arbitrary byte segments. Use the same rendered source for all text routes. Remove the names before attention. Never pass a dataset answer, spelling hypothesis, OCR output or tokenizer label into the writer. A user can ask for projected text after a reply. A copied drawing retains its original pixels, even if no spelling exists. In a pure frame-to-sheet invocation, require both the codebook and the external reading network to be unreachable.

The first emission is the primary result. Mark early terminations, missing names, ceiling stops and empty outputs as returned. Give the public user an explicit prefix route with voluntary action boundaries, including new signs in place of copied pictures. A continuation after a manual edit is separate from the first reply.

## Verification after the original comparison

Run both frozen models without learning. Use the two [passage demonstrations](../../../glance/desk/plan.md), once intact and once after exchanging the students, keeping both the question and the rest of the page fixed. For each model and language use the first intact question and passage to test all transport inputs. Keep the initial typed rendering fixed for each. Check the visual reply for equality independent of tokenization and compare projected text when requested. Recheck a strict input from frames and an output sheet with the external alphabet and any additional interpreter disabled. Test the alternate shaped text route separately.

For each nonempty intact reply with a pictured first action, return that action as a prefix, including its original boundary. Compare the suffix to the rest of the initial reply. Then inject the [same coloured drawing](../../../glance/desk/plan.md) as the first lifted glyph instead, and check the miniature that actually reaches the neural history. The model need not attend to it. Record the complete new reply and report a change in pixels separately from a change of meaning. Do not grade edited cases as ordinary answers. Include one real scan of each demonstration by removing all frame boundaries and presenting the 24-column page of 32-pixel marks to the automatic layer.

Use deterministic single-example CPU decoding with the same 48-action budget, one pinned core, at most 5 GiB, zero swap and at most 90 minutes per arm. Preserve all four original authored responses per arm regardless of quality, and record software, asset, image and timing digests. The wider quality and cost comparison remains the [registered suite](../design.md).
