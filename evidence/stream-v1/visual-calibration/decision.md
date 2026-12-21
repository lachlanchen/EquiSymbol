# Which interpretation of a mark supports a quotation?

[Experiment](protocol.md) · [Lean source](../../../research/formal/VisualCalibration.lean) · [Kernel output](proof.json) · [Finite rank bound](../../../research/formal/QuoteOrSilence.lean)

The question *Who will give the lecture?* invites a name. When a reader points to *binary stars* a useful decision must account for two uncertainties. Is the lecturer named anywhere in the photographed notice? If so, did those particular marks name the lecturer?

## The event being estimated

Fix a visual observation and a deterministic proposed interval. Let $h,m,a$ be the conditional probabilities of a hit, a miss on an answerable page and an absent answer. Put $b=h+m$ and $r=h/b$ for $b>0$. Then

$$
\frac{h}{a}=\frac{b}{a}r,\qquad
\log\frac{h}{a}=\log(\exp u+\exp v)-w+\log r
$$

for positive odds with $u,v,w$ the three logits. This identity only requires that the second probability is **conditional on the answer being present**. The experiment uses the first reader's mass on its chosen interval as an estimate of $r$. A softmax peak need not be a calibrated success probability. Several intervals can be accepted and errors in the camera precede the softmax.

At price $t$ for answering an unsupported question, the incremental value of release is $V=br-t(1-b)$. If $B,R$ are estimates, the sign is stable when the magnitude of the estimated value exceeds

$$
(t+r)|b-B|+B|r-R|.
$$

The bound follows by adding and subtracting $Br$. It distinguishes a missed answer due to placement from a mistake about whether the page contains one.

## Why a posterior over visible shapes matters

Suppose two readings of a blurred word would lead to different answers. Let $i$ index latent interpretations with probabilities $w_i$ given the pixels. Write $b_i$ for answerability and $r_i$ for conditional success of **the same proposed output** given that interpretation. The correct answer mass is $\sum_i w_i b_i r_i$. Multiplying two independent averages loses exactly

$$
\frac12\sum_{ij}w_i w_j(b_i-b_j)(r_i-r_j).
$$

This is a covariance identity. With equally probable interpretations, $b=(1,0.4)$ and $r=(0.1,0.9)$, separate averaging predicts 0.35 for a hit, above the absence probability 0.30. Joint averaging gives 0.23. The two choose opposite actions. To factor the computation exactly one can reweight the second average by $w_i b_i/\sum_j w_j b_j$. A constant conditional success across interpretations also suffices. No explicit enumeration of hidden readings is claimed for the current network. The identity gives a condition on what an adequate compressed state must retain.

## A distinct threshold for each observable group

Let $p_{ki}$ be a randomised release probability on observation $i$ in group $k$, and let $h_{ki},a_{ki}$ now denote joint masses including the frequency of the observation. Require $\sum_i h_{ki}p_{ki}\ge H_k$. A certificate of optimality for the sum of correct decisions consists of nonnegative prices $\lambda_k$ and a feasible policy $q$ such that

$$
q_{ki}=\mathbf 1\{(1+\lambda_k)h_{ki}\ge a_{ki}\},\qquad
\lambda_k\left(\sum_i h_{ki}q_{ki}-H_k\right)=0 .
$$

For each group maximise the augmented linear objective coefficient by coefficient and sum. Feasible competitors cannot benefit from the added term relative to this policy. The certificate is sufficient. It does not assume that a deterministic solution of this form exists at every budget. A boundary tie can require randomisation.

The measured thresholds use the earlier rank rule on hits within **predicted** groups. This is a constraint on the fraction of known good selections discarded. Exchangeability within a group would justify a rank guarantee for that group. A changed source or optical style can violate it. For fixed scores, a wrong group changes the action exactly when the score belongs to the half-open interval from the smaller cutoff up to the larger. The weighted probability of falling in that band bounds the change in the overall release rate. This gives a check on the influence of the visual grouping even when the learned groups and the collection labels disagree.

Eleven results in Lean 4.12 cover the odds calculation, error bound, optical mixing identity, reversal, cutoff band and optimisation certificate. They concern finite real-valued models. Floating point execution, fitted probabilities and empirical transfer require separate checks.
