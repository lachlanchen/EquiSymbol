# Several answers from one image

A heading and a year can look plausible separately and belong to different people. A camera already gives each starting position a row number. A reader can prefer two answers on the same row without discarding other answers. Other applications can supply columns, blocks or pages. No names or words are needed.

[Design and references](plan.md) · [Implementation](../../../../radial/ilm/binding.py) · [Exact comparison](proof.json) · [Independent enumeration](../../../../research/check_ilm_binding.py) · [Tests](../../../../tests/test_ilm_binding.py)

## A rule for any number of outputs

For role $r$, let $s_r(a)$ be the logit at address $a$. A visible address contains a start and a width. Its group $g(a)$ is the group of the start. Each role has a separate refusal address in the common group $\bot$. An invalid address has zero weight. An unknown training label is a missing observation, which can take any value, including refusal.

Let $p_r$ be the softmax of $s_r$ and $P_{rh}$ its total mass in group $h$. The following law multiplies the relative weight of tuples sharing a group by $b\ge 1$. There are no new fitted parameters for a given $b$.

$$
\begin{aligned}
u(a_1,\ldots,a_R)&=\prod_r p_r(a_r)
\left(1+(b-1)\mathbf 1\{g(a_1)=\cdots=g(a_R)\}\right),\\
C &= 1+(b-1)\sum_h\prod_r P_{rh},\\
p(\mathbf a)&=u(\mathbf a)/C .
\end{aligned}
$$

**Normalization.** Under the independent product, agreement in any particular group has probability $\prod_r P_{rh}$. Groups are disjoint. Summing the extra weight therefore gives exactly $C-1$. Every valid tuple remains possible. A finite bonus can reward an incorrect association on a poorly cut row.

**Partial labels.** For fixed observations $a_r$, $r\in O$, replace each observed row of $P$ by a one-hot row at its observed group. Let $C_O$ denote the resulting correction. Summing over the missing labels gives

$$
p(a_O)=\left(\prod_{r\in O}p_r(a_r)\right)C_O/C .
$$

This also covers no observations, all refusals and disagreement. A zero-probability observation has log probability $-\infty$. In particular, a single marginal is $p_r(a)(1+(b-1)\prod_{s\ne r}P_{s,g(a)})/C$. Prefix and suffix products compute all the excluded factors without dividing by a group mass. The derivative of the full log partition with respect to a finite logit equals its marginal. This follows by differentiating the sum of tuple weights, in which the logit occurs once exactly on the tuples that contain its address.

**Maximum.** The largest sum of independent logits is $M=\sum_r\max_a s_r(a)$. Write $M_h=\sum_r\max_{a:g(a)=h}s_r(a)$, taking an empty maximum to be $-\infty$. The winning log weight before normalization is

$$
\max\{M,\ \log b+\max_h M_h\}.
$$

Every tuple lies below one of these two bounds. If the independent maximizer already agrees, its boosted score is in the second term and at least as large as the first. Otherwise it realizes the first term. The groupwise maximizers attain the second whenever it is finite. This proves the formula including disjoint role supports. For ties choose the first address per role in storage order. Distinct groups cannot have the same first-role address. The best tied group is thus the one with the least first-role address. Compare the entire selected tuple to the independent tuple on a final tie. Within one start, shorter widths come first. Refusal comes last.

With $N$ positions, $W$ widths and $R$ roles the forward reductions use $O(RNW)$ work and storage for dense inputs and at most $O(RN)$ aggregate entries. A Cartesian table has $(NW+1)^R$ entries. Floating point sums can round differently at near ties. The mathematical identity concerns exact real arithmetic.

## What the check measures

A one-core process enumerated **550,577** tuples in 1,184 distributions across 400 small batches. The cases covered two to four roles, reordered groups, exact ties, padding, impossible addresses, neutral factors, and partial observations. Every modal tuple agreed. Worst absolute errors in binary64 were $3.56\times10^{-15}$ or less for log partitions and marginals and $1.61\times10^{-14}$ for the gradients. Finite logits of opposite sign and magnitude 30,000 gave finite losses and gradients in four input formats. The reductions promote half precision to single precision. These checks used generated scores and no page labels.

| Starts | Input logits | Possible pairs before masking | Independent, ms | Linked, ms |
|---:|---:|---:|---:|---:|
| 1,024 | 65,538 | 1,073,807,361 | 0.086 | 0.226 |
| 4,096 | 262,146 | 17,180,131,329 | 0.264 | 0.484 |
| 8,192 | 524,290 | 68,720,001,025 | 0.505 | 0.912 |

Each entry is the median of 21 warm single-question selections. Width was 32 with one group per 32 positions and one refusal group. The linked column times selection on a constructed object, excluding input validation and preparation. The independent column times the two argmax operations on the same logits. Neither includes image processing or neural inference. There was no timing run on a dense Cartesian table. The measurements qualify the implementation for an empirical test. They do not show better reading.

## Using the layer

```python
from radial.ilm.binding import Binding

# scores [batch, questions, outputs, positions * widths + 1]
# groups [batch, positions], -1 indicates padding
model = Binding(scores, groups, factor=5)
loss = model.loss(addresses)     # -1 for unknown, -2 for refusal
choice = model.best()
prob = model.marginals()
```

When integrating a new reader, mask any illegal interval before constructing the layer. Use one object per forward pass. Compare with factor one on the identical page and questions. A link can help or hurt even when all scores and parameters are frozen.
