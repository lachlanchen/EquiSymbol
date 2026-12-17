# Read only the probabilities the question uses

[First comparison](README.md) · [Plan](focused.md) · [Training pages](focused-training.json) · [Predictions](focused-freeze.json) · [Full comparison](focused-result.json) · [Execution code](../../../equisymbol/focused.py)

When the camera recognizes a sign, it estimates a distribution over the alphabet. The phrase model needs the highest-scoring shape, its confidence and probabilities for the signs in the current question. It can discard the remaining values after normalization. We retained the original crops, used the same 20,519,132 learned entries and changed the GPU operations. No page or answer was cached. This measures one implementation on a previously scored panel.

## Does the shorter computation preserve what is read?

On the 64 training examples, both implementations gave the same selections and pictures. Median pass time fell 23.3% on the clean images and 19.5% on JPEG. The [first attempt](timing-restart.json) to run on the full panel stopped before its first request. It restored a different set of reference buffers. We used the same capture as on the training examples and required the entire original inventory and alphabet to match.

Of 3,080 comparisons, 3,080 agreed on the optical record and 3,080 on the reply record under the stated tolerances. The full comparison including all image bytes passed on **3,080**. Maximum absolute probability differences were 0 for recognition and 7.15e-7 for the returned interval. We required both to be at most 0.00001. Of 768 warm calls, 768 reproduced their own first output. 3848 calls used the prepared layouts.

## Selection and spelling on the original pages

Each row uses three complete passes over 128 requests on the same RTX 4090 D. The pass and median ratios use the original Qwen3-VL-2B-Instruct clocks divided by the corresponding new times. The last column charges the reader for errors as well as correct answers.

| Print | Original pass (s) | New pass (s) | Saved | Median (ms) | p95 (ms) | Pass ratio | Median ratio | ms per correct spelling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sans | 0.537 | 0.438 | 18.4% | 3.40 | 4.60 | 94.37 | 54.45 | 7.19 |
| Serif | 0.481 | 0.436 | 9.5% | 3.42 | 4.58 | 94.33 | 50.63 | 7.71 |

Both original pass medians fell, but the serif saving of 9.5% missed the required 10% on each print. Keep the original reader. The limit on Chinese news spelling from the original comparison remains below the prespecified quality threshold. These measurements therefore cannot establish a matched hundredfold saving.

## What the clock excludes

Restoring the captured model and focused execution took 3.501 seconds. On the training deployment, adding the execution to a captured reader took 1.407 seconds and allocated 41,101,312 extra device bytes. We used 4,489,480 bytes of pinned host buffers. Peak allocated GPU memory in the repeat study was 317,044,224 bytes.

The board counter rose by 2614.4 J in 25.51 s during collection. This interval includes packaging answers and the erased-question controls. It excludes restoring the model and does not isolate energy used by kernels.
