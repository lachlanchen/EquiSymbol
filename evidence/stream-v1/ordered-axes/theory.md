# Why ask about a page in both orientations?

A square table of equally spaced marks can be ambiguous. The orientation of the paper does not determine the direction of the writing. A model that always declares a square grid horizontal can alter a page even after its two axes exchange roles. We can prevent this failure without trying to read the words.

Let $a,c$ be the estimates of squareness and direction from two axis profiles in their observed order, and $b,d$ the estimates after exchanging the profiles. Give squares and horizontal orientation the positive sign. Use the following projection.

$$
G=(a+b)/2,\quad D=(c-d)/2.
$$

The first estimate is invariant. The second changes sign. A view is authorized when $G$ and $D$ are both strictly positive. The same decision cannot fire on the transpose, and it cannot fire on a symmetric page. For these statements the two profiles must exchange **exactly**. The runtime takes each projected array in contiguous memory order and applies the same single-vector calculation twice. We check exchanged profiles on actual transposed pictures.

## What the projection preserves

For any grid and direction targets $g,t$, write $L$ for the sum of squared errors before projection, using $(g,t)$ for one input and $(g,-t)$ for the other. The orthogonal decomposition is

$$
L=2[(G-g)^2+(D-t)^2]+2[((a-b)/2)^2+((c+d)/2)^2].
$$

The second term is the penalty for inconsistent predictions. Removing it does not increase the squared error on the paired inputs. It also gives the unique closest pair of predictions respecting the symmetry. The result applies to any raw model. In the experiment we train the composited estimates directly.

Subtract the penalty from $L$. If both targets are in $\{-1,1\}$ and the remainder is less than two, then each predicted sign is correct. The constant is sharp. At $a=b=1,c=d=0,g=t=1$ the remainder is two and the controller abstains. For a positive decision, any change of the four raw scores bounded by a radius strictly below $\min(G,D)$ preserves authorization. This is a radius in score space. An image perturbation need not respect it.

The [eleven Lean results](../../../research/formal/OrderedAxes.lean) and [kernel replay](proof.json) concern this decision. They establish no advantage in the language task. Even a correct spacing label may yield a different wrong answer. The paired end-to-end experiment is necessary.
