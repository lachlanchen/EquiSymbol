# Load a verified writer in file order

[First-use profile](../desk-opening/) · [Installed application](../field-studio/) · [24 jobs](../field-batches/)

The first use of the writer took 41.41 seconds to open in a fresh process. Whole-file checks accounted for 20.14 seconds, including a second pass over the shard that contains the source embeddings. Can we remove the repeated reads while retaining the same writer, checks, tasks and physical answers?

## One change to installation

Use the same three files from the pinned upstream release. The new loader will read their bytes sequentially and compute the original SHA-256 digests as it copies into an unpublished reader. Permit only the known parameter names, order of row groups in each projection, tensor types, lengths and dimensions. Preserve all checks on the configuration, index, table projections, geometry, camera, task updates and vocabulary. Reject incomplete, altered, duplicated or extra material before running the body or exposing it to a user.

For the first extended alphabet use the authenticated source embedding already required for the base projection. Release that temporary input at the end of setup. A separately requested lettering camera can still incur its own verification cost. Retain no new pretrained parameter file, no persistent runtime and no unverified cache of earlier startup decisions. Keep the Quick quote path independent of the GPU. Neither the upstream weights nor any fitted update changes.

## Comparison

Use the installed profile in the same checkout with the standard and proposed setup in fresh processes. Give both the exact pictured page and pictured question of job 7 in the registered 24-job list. Start from the same environment and one available GPU. Time opening, the first request and saving all paired streams, and the complete process including imports and teardown. Alternate order in three paired runs, starting with the installed reader in pairs one and three. Include all runs. The primary time is from starting the child process until it reports a saved answer. Report all six timings, ratios and medians, RSS, GPU peak, and which task was exercised. A fresh process can still benefit from operating system file caches. Do not clear system caches on the shared machine.

After timing, compare the complete runtime state at the same point after setup in another pair of processes. Independently hash every named backbone and adapter tensor, the extension rows and positional buffers. Verify the same choices and geometry. Replay all 24 registered jobs in each process and check text, actual stops, output status, acceptance and the exact EQR bytes of the input, question, answer and citation against the original record. Verify the CPU-only path before opening the writer. Also compare the external entry point and the two browser widths before changing the desktop default.

To recommend the new setup require the full comparison to agree with the delivered answers on every addressed field, a median time to saved answer at most 85% of the installed setup and a win in all three pairs. No persistent process. A failure retains the installed version. If a technical run fails, preserve its stage and reason before another attempt. This is a local installation result. It cannot establish better language quality.

Run serially on one pinned CPU and one RTX 4090 D, with 14 GiB host memory, no swap, 16 GiB peak GPU allocation, 60 minutes per stage, 1 GiB new storage and at least 48 GiB free. Reuse existing model files. Do not collect user prompts.
