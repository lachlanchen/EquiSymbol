# When a change in the prompt changes a choice

[Loss and training rule](method.md) · [Lean source](../../../research/formal/VisualChange.lean) · [Kernel audit](axioms.json)

A teacher can prefer two different replies, and the student can reproduce **exactly** the change in the teacher's direction while preferring the first reply twice. This matters for using a prediction loss on visual language. The target constrains what changes between two readings. Both free decisions also depend on what the readings have in common.

### What the loss rules out

Take the two normalized visual prompt states $u,v$ and teacher states $a,b$. Write $x=u-v$, $y=a-b$ and $L=\|x-y\|^2/(t+\|y\|^2)$, with $t=1/25$. Each state precedes its first answer position. The teacher has no answer to read. The loss for any unchanged pair $u=v$ is $\|y\|^2/(t+\|y\|^2)$. Beating this value is equivalent to $2x^\top y>\|x\|^2$. The predicted change must have a positive projection along the target, and a very large change in the right direction can still miss the criterion. When both targets coincide the bound is zero.

### A decision threshold

Suppose two first action addresses differ. Subtract the second tied output row from the first to obtain $w$. Normalizing each hidden state rescales the two competing scores on that row by the same positive number. This leaves its preferred address unchanged. Let $m=w^\top y$ and $b_0=|w^\top(u+v)|$. Cauchy–Schwarz gives
$$
(w^\top x-m)^2\leq \|w\|^2 L(t+\|y\|^2).
$$
If $m>b_0$ and the right side is strictly smaller than $(m-b_0)^2$, both visual decisions prefer their own address to the other one. With $b_0$ set to zero, only the signed ordering follows. The exact test for both preferences is $w^\top x>|w^\top(u+v)|$. It can hold even when the conservative bound fails. A claim about the free winner requires every rival, including the two stops. Neither two-way comparison addresses later action choices. For a shared initial action there is no such distinction at the first step.

### Why the mean matters

Take $w=(1,1,0)$, teacher states $(\pm3/5,0,4/5)$ and visual states $(\pm3/5,4/5,0)$. All four have unit length. Their signed changes agree, and the loss is zero. The teacher margins are $3/5$ and $-3/5$. Both student margins, $7/5$ and $1/5$, are positive. The answer loss therefore remains in both optimized conditions. The test compares freely written answers to different questions about one image, as well as corpus scores that do not supply the target words.

The Lean statements use real vectors. Numerical checks on stored activations and the actual free replies are separate measurements. No assumption of calibrated answer probabilities or exact real arithmetic on the device is required by the experiment.
