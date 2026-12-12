# Locality in a visual language model

We removed all readings and placed each of 192 images at one merger address in the frozen [Qwen3-VL-2B visual encoder](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203). The visual input to the encoder remained identical. The lossless stream preserved all 192 original rectangles in order. Only the encoder view uses 32 × 32 pixels per position.

We replaced every fourth image in each 8 × 8 array with the following image. At each visual connection we ranked the 64 positions by the change in their 2,048-dimensional feature vectors. Each table entry counts how many of the 16 replacements ranked in the top 16. The number in parentheses uses the same ranking and shifts the expected addresses one place.

| Training images | Block 6 | Block 12 | Block 18 | Final merger |
|---|---:|---:|---:|---:|
| CDLI signs, supplied boxes | 16 (0) | 13 (2) | 11 (3) | 8 (5) |
| Historical forms | 16 (0) | 15 (0) | 16 (0) | 11 (2) |
| Typed alphabet | 16 (0) | 14 (2) | 15 (1) | 13 (3) |

Every vector changed, including those at the other 48 positions per array. At the first connection, the median change on a replaced cell exceeded the median on an untouched cell by factors of 4.64, 5.22 and 8.81. The first connection offers a training target with a strong local signal on these three arrays. This intervention tests location. It cannot establish separation of signs in an unmarked photograph, character identity or meaning. The original rectangles remain available because contextual vectors mix information across positions.

The 768 input patches agree with an independent pass through the installed processor to within 1.20 × 10⁻⁷, and the largest activation difference is 0.000148. The visual weights contain 406,957,056 parameters. No language decoder ran. The comparison used one CPU thread, a 5 GiB memory limit and zero swap. The [test plan](../visual-slot-plan.md), [measurements and hashes](visual.json), [runner](../../../research/check_visual_slots.py) and [visual interface](../../../radial/stream_visual_slots.py) accompany the [source inventory](../clay/sources.json).
