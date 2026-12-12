# What a narrower layer can recover

Let $A$ have one row for each calibration position and one column for each retained gated activation. Fix one output coordinate of a down-projection. Write $y$ for the contribution of the deleted channels at that coordinate. For $\mu>0$, the correction $w$ added to the retained weights minimizes

$$J(w)=\|Aw-y\|_2^2+\mu\|w\|_2^2.$$

The [implementation](../../../radial/stream_slim.py) uses the retained principal block of the calibration Gram matrix and the product of its retained–omitted block with the omitted weights. The damping is 1% of the **original** mean Gram diagonal. The same solve handles every output coordinate. The checkpoint has smaller dense tensors and needs no correction pass at inference.

## A bound even if the solve is inexact

Set $r=A^\top(Aw-y)+\mu w$. For any change $v$,

$$J(w+v)-J(w)=\|Av\|^2+\mu\|v\|^2+2\langle r,v\rangle.$$

The exact solution is unique because the second term is positive for nonzero $v$. Taking $w+v=0$ shows that its **unpenalized** activation error cannot exceed the error from deleting the same channels with no correction. For a candidate with nonzero residual, completing the square gives

$$\mu [J(w)-J(z)]\le \|r\|^2 \quad \text{for every candidate } z.$$

The [Lean file](../../../research/formal/StreamWidth.lean) verifies the Gram equation, remainder identity, strict optimality conditional on an exact solution, deletion comparison, residual bound and a counterexample. The results refer to real arithmetic on the displayed arrays. They do not certify a floating-point implementation. [Lean 4.12 axiom trace](width.json) covers 11 declarations.

In the [step 8,192 measurement](../width/8192.json) the largest **relative** normal residual across the four narrower networks and 16 layers was $7.43\times10^{-15}$ in the double-precision solve. After reducing the hidden width from 1,728 to 1,664, summed squared calibration error with the correction was 71.4% of plain deletion. The stored weights undergo another rounding step. Neither the relative residual nor the local calibration comparison bounds the full language loss.

## A transfer counterexample

With one calibration row $A=1$, response $y=2$ and $\mu=1$, the optimum $w=1$ reduces squared error from 4 to 1. A subsequent row with the same retained activation and response $-2$ incurs error 9 instead of 4. Thus, even an exact correction can hurt on a different source. The [decision rule](../thinning-plan.md) measures this risk on separate language positions and at two stages of training.
