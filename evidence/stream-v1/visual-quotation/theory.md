# Which writers preserve arbitrary changes to a drawing?

[Lean file](../../../research/formal/VisualQuotation.lean) · [17 checked statements](proof.json) · [Scope of the experiment](protocol.md)

A user wants the seal form of a character. Suppose we replace every specimen in the book by a different drawing. At fixed labels and layout, which answer should change? A quotation should return exactly the replacement of the previous answer. A question about which drawing has the most strokes could require a different address. The following result applies to the first task.

## Binary tests suffice

Fix a request, visible headings and geometry. Assume the reader gives one answer, with no abstention, from pages indexed by a nonempty finite set $I$. Handle failed openings separately. Let $v:I\to X$ fill the slots with arbitrary values. The reader can use the values, even generate new ones. Denote its reply by $R_X(v)$.

For **every** map $b:X\to\{0,1\}$ require

$$b(R_X(v))=R_2(b\circ v).$$

Then there is a unique index $j$ with $R_X(v)=v(j)$ for all alphabets and pages. Feed distinct addresses into the slots and take $j=R_I(\mathrm{id})$. Apply the binary test both to the original page and to the addresses with test $b\circ v$. Every bit agrees, including the bit testing equality to $v(j)$. Conversely every such projection passes. The argument uses the evaluation-at-identity construction of the [Yoneda lemma](https://stacks.math.columbia.edu/tag/001P). Here the conclusion for all relabellings follows from tests with just two output marks.

Even checking every injective renaming is insufficient. A writer could quote the first of three marks when the first two agree and otherwise quote the third. It survives renaming. Merging the first two can reverse the decision. The Lean examples are `rename_only` and `merges_matter`.

## Randomised answers and finite checks

Let $R_X(v)$ now be a distribution on a finite $X$. Allow error at most $\epsilon$ between the probability of a positive bit on its output and the probability of returning true from the corresponding binary page. Write $p=R_I(\mathrm{id})$. For **every** event $A$,

$$\left|R_X(v)(A)-\sum_{i:v(i)\in A}p_i\right|\le 2\epsilon.$$

The two binary experiments have identical input pages. The triangle inequality gives the bound, including for the event of producing a value outside the page. With zero error the law is uniquely a distribution on addresses pushed through the current contents. Two addresses with the same image contribute **both** masses. Maximising a single address and maximising the probability of its image need not agree. The experiment uses distinct ink within a page.

If the architecture already makes its selection independently of the payload, assign each slot a distinct binary code. One test page per bit recovers the address. At least $\lceil\log_2 |I|\rceil$ such bits are necessary. Under a common distribution on slots the sum of bit-error probabilities bounds the probability of missing the target, without an independence assumption on the bits. Four binary pictures suffice for up to nine fields. These short checks alone cannot certify an unrestricted black box.

## Relation to reading

[Pointer networks](https://arxiv.org/abs/1506.03134) select positions. [Key–value memory networks](https://aclanthology.org/D16-1147/) separate the representation used for lookup from what is read. The separation in this experiment is enforced at the pixel boundary. Only the request and caption crops enter the selector. The output can carry an unknown alphabet. [OCR-free document generation](https://arxiv.org/abs/2111.15664) also allows visual input but can produce text beyond the displayed values. A full language system needs both capabilities. Perfect substitution behaviour is consistent with always returning the wrong row.

Run the kernel and axiom check from the repository root with Lean 4.12 and the matching mathlib build.

```sh
python -m research.check_stream_theory --output /tmp/quotation.json VisualQuotation
```
