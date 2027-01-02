# How much can spacing alone repair?

[Camera comparison](protocol.md) · [Lean source](../../../research/formal/ReadingSpaces.lean) · [Kernel check](kernel.json)

A camera that preserves every letter has a measurable limit. Let $x$ be the reference line, $y$ a reading, $e$ the operation that removes spaces and $d$ unit edit distance. Count insertions, deletions and substitutions once. With an unrestricted choice of where to place spaces,

$$
\min_{w:e(w)=e(y)} d(x,w)=d(e(x),e(y)).
$$

Every alignment projects to an alignment of the letters. A space edit can disappear and a substitution involving a space can become a letter insertion or deletion. No edit becomes more expensive. Conversely, follow an optimal alignment of the letters. Whenever the next reference letter has spaces before it, put the same spaces in the output and match them for free. Finish by copying any remaining reference spaces. This produces a witness attaining the bound even in the presence of mismatched or repeated letters. The witness may include more than one space between two marks, or spaces at the edges.

For a line with given outputs $y_0$ and $y_1$ sharing the same letters, the maximum reduction over $y_0$ is $d(x,y_0)-d(e(x),e(y_0))$. The fraction attained by $y_1$ can be negative. We report it only for a strictly positive denominator. This statement concerns a transcription. It places no bound on the correctness of a downstream answer.

## Which placements are available?

The unrestricted witness can be impossible for the real camera. A space already present must remain. An added space needs its own region of low ink, cannot split a crop without leaving both neighbours a centre pixel and cannot move the edge of an anonymous shape. The normalised transcript also removes outer and repeated whitespace.

Represent the feasible strings as a chain of required letters, required spaces and optional spaces. Let $C_i(j)$ be the least unit edit distance between a suffix of $j$ reference marks and any string allowed from position $i$. Use $C_{\rm end}(j)=j$. When position $i$ requires $b$, the three choices are to produce $b$ alone, to align the first reference character $a$ with $b$, or to skip $a$,

$$
C_i(j)=\min\{1+C_{i+1}(j),\quad [a\ne b]+C_{i+1}(j-1),\quad 1+C_i(j-1)\}.
$$

For $j=0$ only the first move applies. An optional space adds a fourth candidate $C_{i+1}(j)$, omitting the space at no cost. The Lean check proves the unrestricted minimum and the two alignment recurrences in terms of integer budgets. It does not verify the Python code or the camera.

## Numerical check

This additional diagnostic was specified while the spacing trial was underway, before inspecting new test outcomes. Keep all primary decisions unchanged. After the original checks, measure these minima in order on every new question and passage in each printing.

1. Erase all spaces on both sides, the unrestricted minimum.
2. Allow one space or none at every internal boundary. Use no initial or final spaces.
3. Preserve all spaces present in the normalised original reading. Allow one additional space at any other internal boundary.
4. Also require physical eligibility for every addition. Recover these sites from the original pixel columns and the frozen camera cuts. Use no learned scores for this step.

Check that both new policies lie inside the last class. Validate each minimum by constructing an attaining transcript and computing its ordinary edit distance with a second implementation. Test short chains against exhaustive enumeration. Retain and count missing or incompatible fields separately. Report the editing bounds only over common intact readings with a fixed nonspace stream. Report physical eligibility before any deployment length cap and check that the selected witnesses fit it. Check all raw scores against the frozen ledger. No new language or optical model call, learning or choice of threshold. Use one CPU, at most 3 GiB of memory, no swap, at most 35 minutes and 100 MiB of additional working storage. Publish only aggregate numbers and digests.
