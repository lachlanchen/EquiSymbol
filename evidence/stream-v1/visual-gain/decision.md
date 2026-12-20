# Choosing the upper layers from a pictured question

The prediction update can help short answers and hurt translation. A single model can use the first 18 blocks as common computation. The entire prompt is available there before the answer begins. From its last state $h$, the decision uses one score

$$s = w^\top x + a,\qquad x=h/\max(\|h\|_2,10^{-12}).$$

The remaining ten blocks apply the learned residuals if $s>0.05$. At equality the original parameters win. All subsequent glyph feedback retains the choice. In a conversation each follow-up recomputes the history under the new choice. Reusing upper-block keys from a different decision would give a third behavior. In batches the implementation computes the residual on all rows and selects after addition. The decision saves a second generation compared with trying both behaviors. It makes no guarantee of faster decoding than an individual behavior.

## What fitting estimates

Measure the difference $y_i$ in utility of two complete free answers to each training question. With fixed visual features and arbitrary real targets, fit the intercept and slope by minimizing

$$J(w,a)=\sum_i (x_i^\top w+a-y_i)^2+\|w\|_2^2.$$

The intercept is unpenalized. For the residual vector $r=Xw+a\mathbf{1}-y$, the normal equations are $\sum_i r_i=0$ and $X^\top r=-w$. In [VisualBenefit.lean](../../../research/formal/VisualBenefit.lean), `objective_gap` proves that any displacement $(d,t)$ from an exact solution increases this objective by

$$\|d\|_2^2+\|Xd+t\mathbf{1}\|_2^2.$$

Centering gives a positive definite system even when some observed visual coordinates coincide. The [fit](../../../research/visual_gain/fit.py) reports both the constant predictor's loss and the largest absolute residual in the original normal equations. The identity concerns real arithmetic. A small numerical residual measures agreement with the equations.

## What the score can guarantee

Write $c=0.05$ and consider an ideal choice paying this cost in utility units for activating the update. It could realize $\max(0,y-c)$ if it knew the two free replies. The choice based on $s$ obtains $(y-c)\mathbf{1}_{s>c}$. The difference is nonnegative and at most $|y-s|$. The decision is optimal for that item whenever $|y-s|<|y-c|$.

There is a further distinction between measuring each behavior separately and mixing both in one inference batch. Let $u_i$ be the actual utility gain after the activation charge and $e_i$ the shortfall against the selected behavior measured separately. For **any** set of questions with $|y_i-c|\ge m>0$, the theorem `collection` gives

$$\sum_i[\max(0,y_i-c)-u_i]\ \le\ m^{-1}\sum_i(y_i-s_i)^2+\sum_i e_i.$$

A reply can change because of rounding, even with identical visual inputs. The comparison therefore replays each packet and measures actual answers in addition to checking the choice. The theorem separates a prediction error from an execution discrepancy. It gives no distribution-free transfer claim from calibration to a new language, and a single reference can undervalue correct alternative responses. The reported task scores use the ordinary uncharged utilities. The cost is a decision preference, not latency or an adjustment to grades.

[Ten checked statements](proof.json) · [Prospective conditions](protocol.md) · [Source selection](sampling.md)
