# Finding a sign before reading its name

On the [four story typefaces](README.md), a 32-byte pattern found the same character in a passage for 1,582 misread occurrences in pictured questions. Matching the proposed spellings gave 501 such occurrences with no false link. **When the names were usually right, matching by name covered more of the page.**

Take a cut from the page and a cut from the question. Trim the white borders of each. Average the ink on a 16 by 16 grid, threshold at 128, and keep **all** matches of a nonempty binary pattern. These are 256 bits of shape per key. A repeated sign can have several locations in one passage.

## Match on the camera's own rectangles

The search used the cuts saved by the trained reader and the actual source pictures. We then scored question marks containing a single Han character centre that lay in no other rectangle. Both ends must isolate that same character to count as a correct link. An occurrence succeeds under *Any* if at least one link is right. Under *Clean*, at least one must be right and none can be wrong. A missed question character cannot earn credit. *Misread and clean* also requires that the question camera assigned a wrong name or none to the isolated character.

| Method | Links | Wrong links | Any | Clean | Misread and clean |
|---|---:|---:|---:|---:|---:|
| Proposed spelling | 26063 | 1484 | 9707 | 9180 | 501 |
| Trimmed pixels | 18032 | 0 | 7281 | 7281 | 1570 |
| 16 × 16, bytes | 18032 | 0 | 7281 | 7281 | 1570 |
| 16 × 16, binary | 18125 | 0 | 7314 | 7314 | 1582 |
| 8 × 8, binary | 18256 | 8 | 7372 | 7368 | 1606 |

The four settings repeat the same 226 passages with two questions apiece. Of 17,856 Han question occurrences, 12,136 have a match somewhere on the corresponding page. In 12,013 cases the camera isolated the query and at least one true partner. Of 4,024 isolated but misread query occurrences, 2,716 had such a partner. The 16 × 16 binary keys found 1,582 of these 2,716. There were no wrong links among the 18,125 links scored under that rule. This excludes proposed links from marks outside the query population. Other print sizes, lighting or compression could change this count.

## Dependence on type and position

| Type | Trimmed shapes | 16² binary shapes | Forced misses at 8² | Reachable | Clean by name | Clean at 16² | With known cuts at 16² | Misread and clean by name | Misread and clean at 16² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UKai | 2400 | 2394 | 2 | 2998 | 2802 | 2002 | 3030 | 5 | 8 |
| Long Cang | 4390 | 3406 | 2 | 3020 | 2430 | 1719 | 2886 | 73 | 238 |
| QingKe HuangYou | 2391 | 2348 | 62 | 3010 | 1271 | 2038 | 3011 | 365 | 1210 |
| XiaoWei | 2366 | 2366 | 85 | 2985 | 2677 | 1555 | 3031 | 58 | 126 |

With the printed positions known, we cut all 42,404 Han occurrences per face into cells using the writing baseline and advance. Suppose a complete answer key is available for **this very sample**. For any picture, the best fixed label is the most frequent character with that picture. Adding those frequencies bounds the correct count and the choices attain the bound. Overhang and neighbouring ink can give a single character many different keys.

The 16 × 16 binary patterns caused zero forced errors in all 169,616 labelled cells. At 8 × 8, 151 misses were unavoidable even with that answer key. Thickening or thinning each stroke separately, with or without rounding to bytes, also left zero forced errors on these cells. The [pen calculation](../../../docs/reading-mathematics.md) explains why fixed-strength strokes before rounding are special and gives a counterexample after rounding. Here different positions with the same character sometimes merged without merging their labels.

On QingKe HuangYou, the second look answered none of 452 questions, yet shape matching cleanly located 1,210 misread question marks. These links can carry identity through uncertain print. They give no reading of the unmatched words or guarantee of a correct answer. The comparison uses identical type within each pair, with no camera noise beyond the original rendering and segmentation. It warrants testing a visual link within the reader. Replacing names everywhere would sacrifice coverage in three faces.

The [calculation](../../../research/local_glance/identity.py) verified 2,712 archived picture addresses and took 97.1 seconds on one CPU core with 1.71 GiB peak cgroup use and zero swap. The first count stopped on a missing zero-frequency bucket. The completed run restores the archived counter convention and checks both fields against the [prior counts](centres.json).

[Plan](shape-identity.md) · [Counts](identity.json) · [Matcher](../../../equisymbol/sign_matches.py) · [Test cases](../../../tests/test_sign_matches.py) · [Find repeated pixels in the app](../reading-room/)
