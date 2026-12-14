# Can the reader distinguish what the pen actually wrote?

The [small visual writer](design.md) has a 96-dimensional first optical layer and a 256-dimensional ink plane. Many arbitrary real images can give exactly the same optical projection. A more useful question concerns the subset of images that this particular pen can draw. Weight sharing restricts that set in a way that can be checked without sampling it.

## A separation property for generated images

Let $A$ be any real matrix, $b$ a fixed pixel bias and $f$ a nondecreasing scalar function applied to every pixel. Set

$$
p(u)=A^\top u+b,\qquad X(u)=f(p(u)),\qquad R(x)=Ax.
$$

In exact arithmetic, $R$ separates every two distinct pictures in the range of $X$. No full-rank assumption is needed. In particular $f$ may be a sigmoid followed by rounding to one of 256 shades. The pen need not be differentiable. An extra fixed bias of the eye cancels on subtraction.

To see this, subtract the two logit vectors. The transpose gives

$$
\langle u-v,R(X(u))-R(X(v))\rangle =
\sum_i (p_i(u)-p_i(v))(X_i(u)-X_i(v)).
$$

Every summand is nonnegative. A changed shade requires a strictly ordered pair of logits, so each changed pixel contributes strictly positively. Thus equality of the two linear readings is equivalent to equality of the two pictures. Different motor states can still produce the same picture. The result concerns the image itself, which is what a later step receives.

The restriction is consequential. With $A=(1,0)$ and a separately learned pen whose only nonzero coefficient acts on the second pixel, the pen can change that second pixel while the eye remains constant. A separately trained pen could also succeed. Test both with equal initial predictions.

This proof uses elementary monotonicity and a matched transpose. Weight tying itself has a long history. For instance, [Im, Belghazi and Memisevic](https://arxiv.org/abs/1506.07643) studied when an autoencoder defines a conservative field. Here the object of interest is separation of the quantized images admitted by a particular writer. The property applies to single generated stamps up to the preactivation of the first optical layer. It has no implications by itself for arbitrary input photographs, longer copied strips, the downstream compressions or the correctness of a reading.

## Checks and limits

The [Lean source](../../../../../research/formal/StreamCursive.lean) and [kernel report](../../../theory/cursive.json) cover the signed identity, strictness, separation, a sufficient numerical margin, the nullspace obstruction and the parameter comparison. The proof abstracts the monotone scalar transfer. It does not certify a floating-point matrix kernel. For example, two exact responses separated by less than one rounding bin can coincide in the machine. This matters especially close to a shade boundary.

For each fitted arm, use every committed drawn stamp before any benchmark score is consulted. Keep multiplicities and all shapes, including any blank. Group by the 256 physical bytes and measure exact row collisions after the first projection in float32 and bfloat16. Report the corresponding collision counts after the local nonlinear map. For a second check, retain the first 16 training requests in their recorded order, every adjacent distinct drawn pair under the supplied training history, both motor states, and any violations of strict positive work under floating-point synthesis. Count changed pixels when the matrix computation is repeated in binary64. Check the same pairs again under the untied model, without assuming the theorem. A finite sample cannot certify unseen machine outputs.

In training, a perturbation $D$ of the shared matrix perturbs both the reading matrix and the transposed writing matrix. Pairing the two partial differentials with $D$ and $D^\top$ gives $G_{\rm read}+G_{\rm pen}^\top$ in reading coordinates. The control stores the pen already in reading coordinates. A [gradient check](../../../../../research/measure_stream_cursive.py) compares every entry at initialization and [a fixture](../../../../../tests/test_stream_cursive.py) checks the two paths independently. The new spelling objective stops its derivative at the saved drawing. The original interpreter remains in the training loss, while the interpreter shipped in the compact route shares the eye.
