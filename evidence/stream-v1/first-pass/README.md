# First use of the visual writer

The median time from a new process to the first saved answer fell from 41.35 to 20.65 seconds on one RTX 4090 D. We retained the same 509 arrays, 24 job results and 62 paired glyph files. This change shortens the wait when a reader opens a workspace. It leaves the trained weights, accuracy and memory required on the GPU unchanged.

[Comparison plan](protocol.md) · [Six measurements](cold.json) · [State and answers](panel.json) · [Command and browser](application.json) · [Loader](../../../equisymbol/first_pass/) · [Test code](../../../research/first_pass/)

## A file is read once during setup

The writer uses Qwen3-4B-Instruct-2507 and a visual alphabet with learned updates. The [earlier measurement](../desk-opening/) found two reads for verification of one parameter file. The loader now checks each tensor in the incoming stream, fills the corresponding part of a private model and verifies the full digest before allowing inference. It retains the verified embeddings just long enough to project two visual alphabets. Starting a separate lettering camera can incur additional checks. No background process or additional copy of the weights is required.

## Three paired launches

We used the image and pictured question of job seven from the [original 24 jobs](../field-batches/). Each job used Ask a page. Each process opened a new workspace, produced an answer and saved all four paired streams. Saved includes imports and writing the files. Setup and Question are inside this interval. Process includes exit. CPU records processor time. RSS is peak resident host memory. GPU records peak allocated tensor memory.

| Pair | Loader | Saved s | Setup s | Question s | Process s | CPU s | RSS MiB | GPU GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Earlier | 41.92 | 39.99 | 0.99 | 43.62 | 25.07 | 2862.45 | 9.59 |
| 1 | One pass | 20.97 | 18.03 | 0.73 | 21.77 | 14.70 | 2151.01 | 9.59 |
| 2 | One pass | 18.81 | 16.79 | 0.73 | 19.53 | 13.34 | 2154.96 | 9.59 |
| 2 | Earlier | 41.32 | 38.88 | 1.11 | 43.16 | 24.99 | 3254.04 | 9.59 |
| 3 | Earlier | 41.35 | 38.17 | 1.00 | 42.90 | 24.26 | 3431.86 | 9.59 |
| 3 | One pass | 20.65 | 17.42 | 0.79 | 21.65 | 14.63 | 2150.86 | 9.59 |

The new setup took 0.500, 0.455 and 0.499 times as long as the earlier one in the three pairs. The ratio of medians was 0.499. The threshold was 0.85 with improvement on each pair. File caches were left alone. One machine and three pairs give limited evidence about timing on a new installation.

## Identical results

The [first](first-state.json) and [second](stock-state.json) inventories have the same checksum. They cover 509 named arrays with 7,918,915,584 bytes in total, including visual projections, task updates and positional buffers. After hashing, each reader reproduced all 24 outputs of the original list. The comparison includes status, acceptance, stopping and the original and interpreted ink of every question, page, answer and citation.

The staged desktop command replayed the 24 jobs outside the checkout, including six reuses of earlier streams, in 28.22 seconds. The CPU operated alone until request five. Browser checks covered 10 examples at each of two widths (1,370 and 390 pixels), plus two CPU quotes. The browser contacted only the local app, which released its port on exit. These are repeated application checks. They verify the delivered behavior on known cases.

The one-pass setup applies to the browser, batches and field tasks. Ordinary single-page commands that use the original CLI still use their original setup. Each new session checks its own files.

## Workstation replay

Run `tools/ilm-first-pass --no-open` in this checkout for a foreground session. Use the printed loopback address on the same machine and Ctrl+C to close it. The [desktop command](../../../tools/first_edition.py) requires the verified previous installation and checks the staged command before activation. These tests ran serially on one CPU core with no swap.

## Desktop access

The verified [command and menu](active.json) open the new workspace. Choose **EquiSymbol Glyph Studio** or run `~/.local/bin/ilm-glyph-studio` on the training workstation. **Ask a page** loads the writer on demand. **Quick quote** uses only the CPU. When the page is open, **Use as input** moves a saved reading back into the input panel. Check the original ink before relying on the interpretation.

[English desktop](app-en-notice0.png) · [Chinese narrow display](app-zh-notice1.png) · [Reusing ink](../../../docs/linked-pages.md) · [Arithmetic comparison](../ordinary-work/)

The screenshots show repeated notice examples. On [a separate directory task](../service-rows/) the writer often dropped digits. Copying the right information remains a separate problem from preserving the pixels of a selected answer.
