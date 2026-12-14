# Whole-image loss and the four-symbol code

A pixel predictor that averages two possible letters may draw neither. Under squared error the best prediction for a distribution over pictures $v_i$ with probabilities $p_i$ is $\mu=\sum_i p_i v_i$. The [mean identity](../../../../research/formal/StreamPage.lean) gives the full risk as the risk at $\mu$ plus $\|x-\mu\|^2$. With exact impression as the target, a decision $a$ incurs risk $1-p_a$. A most probable image therefore minimizes the expected number of wrong images. Two spellings with identical ink belong to one class for this purpose. The optimal spelling can still differ from the name assigned to that image.

## A restricted visual classifier

Each distinct training impression has rank $r$ in the order of the digests of its ink. Set $a=\lfloor r/223\rfloor$ and $b=r\bmod 223$. The four coordinates over the prime field of order 223 are

$$
c(r)=(a,\ b,\ a+b,\ a+2b).
$$

The 48,348 ranks occupy a prefix of the $223^2$ pairs. At any one position the vertices $e_k-\mathbf1/223$ have equal norm and any two distinct vertices have squared distance 2. Subtracting a common scalar from one coordinate's logits changes no probability. Any two positions recover both $a$ and $b$ since the corresponding rows of the generating matrix are independent modulo 223. Distinct complete codewords agree in at most one position, hence their squared distances are 6 or 8. A global promise of equal distances for all the pictures would be false.

For scores $l_{jk}(x)$ obtained from a drawing $x$, use
$$
s_r = \sum_{j=1}^4 l_{j,c_j(r)}(x),\qquad
q_r = \frac{\exp s_r}{\sum_{u=0}^{48347}\exp s_u}.
$$
This is the product of four independent categorical laws **conditioned on the event that their tuple is an admitted image**. There are only 48,348 admitted tuples among $223^4$. Four separate argmax choices can give an invalid tuple. Taking four losses independently would discard the gradient of the conditioning term. For an observed impression $t$, direct differentiation gives
$$
\frac{\partial(-\log q_t)}{\partial l_{jk}} =
\sum_{r:c_j(r)=k}q_r-\mathbf 1\{c_j(t)=k\}.
$$
The [fixtures](../../../../tests/test_stream_impressions.py) compare this result with automatic differentiation and enumeration of the product distribution, including a truncated bank. The full comparison enumerates all admissible pictures in both conditions. The model's scores are additive across the symbols. It cannot express an arbitrary law on 48,348 images.

## What can be certified

If $s$ coordinates are received and $e$ of them are wrong, two different candidate images within that radius would agree at least $s-2e$ times. Whenever $2e+1<s$ there can only be one. This handles a single substitution or two erasures. A model that independently predicts two wrong symbols may already be outside the guarantee.

For a proposed image $u$, compute $d_j=l_{j,c_j(u)}-\max_{k\ne c_j(u)}l_{jk}$. Every other image must lose at least $d_j$ at each differing coordinate. It can avoid at most the largest positive margin. Thus, for every $v\ne u$,

$$
s_u-s_v\ \ge\ \sum_j d_j-\max(0,\max_j d_j).
$$

A positive right side certifies strict optimality under the scores. Failure to certify leaves the ranking open. A single *arbitrarily* confident error can overturn a soft decision even if the discrete correction radius would suffice. The [Lean file](../../../../research/formal/StreamImpressions.lean) proves the concrete modular injectivity, correction radius, score bound and mode decision result. Its [audit](../../theory/impressions.json) covers nine declarations. The numerical training procedure, accuracy and the gradient comparison run separately.

## Accounting

| Component | Dense | Four symbols |
| --- | ---: | ---: |
| Shared feature architecture | 395,264 | 395,264 |
| Final affine parameters | 12,425,436 | 229,244 |
| New trainable parameters | 12,820,700 | 624,508 |
| Shared bank, raw bytes | 12,377,088 | 12,377,088 |

The classifier ratio is 54.20 and the new layer ratio is 20.53. Both systems also need the same original painter and optical measurements. The small layer derives a table of four symbol indices per picture at load time. The realized reduction in memory and time depends on the bank and the normalization implementation. [Design and resource limits](design.md).
