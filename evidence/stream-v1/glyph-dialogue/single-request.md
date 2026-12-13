# What changes in a single request?

[Training design](training.md) · [Preflight](preflight.json)

The CPU fixture checks the algebra of a complete and an incremental pass. In the single-GPU preflight the highest scoring action differed once among 48 teacher-forced comparisons for each trial adapter. Inputs were in the same order, but bfloat16 operations at different matrix dimensions need not have the same result. A response is autoregressive. Even a single early change can alter the rest of the visible output.

After the [primary comparison](design.md), rerun all four requests for each of the **first 16 reserved families** in the recorded rank order, individually on the same GPU. Use the unmodified supplied entry, deadline of 256 actions and the actual interactive API for the direct and smaller direct variants. Keep original outputs, including mismatches. Check each of the following.

* Compare all actions, the physical reply as a whole, stop, reading, number and order of visual slots, and the full illustrated criterion. Count changes in both directions. The unit is one complete reply. An entire identical prefix has to end the same way for action agreement.
* Reconstruct the input and exported answer without a transcript. Verify the RGBA of every returned drawing against its source and verify that independent address recovery in the exported stream retains each unnamed original.
* Record latency including assembly of the visible reply and separate it from the time needed to load the models. Log peak allocation. Test the smallest usable path without a GPU-resident Qwen visual encoder.

The repeated 64 questions are a sensitivity check. They cannot alter which arm passed the primary test. Keep individual wording and pictures in their originating workspaces.
