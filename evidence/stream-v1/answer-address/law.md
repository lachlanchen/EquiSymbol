# When a line supports a calculation

One action $z$ can be a quotation or a way to write a number. Different ways to calculate the same number are alternatives. We preserve the address of a verbatim quotation because its returned ink can contain more information than its transcription.

Let $q_z$ be the original action law, with $\sum_z q_z=1$. Each view $i$ has $n_i$ owned starts and strength $s_i$ from the contextual image reader. Write $u_i=\exp(s_i)$ and $u=\sum_i n_i u_i/\sum_i n_i$. Page uses $e_z=u$ everywhere. Address uses $u_i$ for an action located in view $i$, $\sqrt{u_i u_j}$ for two operands and $u$ for a literal.

$$Z=\sum_z q_z e_z,\qquad P(\varnothing)=(1+Z)^{-1},\qquad P(z)=q_z e_z/(1+Z).$$

A category with prior mass $b$, conditional probabilities $a_z$ and within-category normalizer $N=\sum a_z e_z$ receives weight $bN$. Its conditional probabilities become $a_z e_z/N$. Their product, divided by $1+Z$, recovers each action's probability. Empty categories receive zero mass throughout. For a quote the strength is constant for every owned interval in the same view. We can consequently adjust only the view probabilities. The network never makes an additional table of interval-level evidence.

The distinction for a two-location comparison has an exact expression. If a reference rule checked one of the two locations uniformly at random, its unnormalized mass would exceed that of Address by

$$\frac12\sum_{i,j}q_{ij}(\sqrt{u_i}-\sqrt{u_j})^2.$$

The difference vanishes precisely when every positive-mass pair has the same strength at both ends. Thus the geometric rule discounts disagreements. This identity compares two choices for the pair weights before normalization. Page uses the mean over the entire page and can be above or below either. The identity alone cannot establish better accuracy.

For a class $A$ of outputs with prior mass $q(A)$ and lower evidence bound $l$, a competitor $B$ with upper bound $h$ cannot overtake it when $l q(A)>h q(B)$. The empty outcome supplies a separate weight of one. Equal strengths preserve the complete positive law. One-view inputs therefore have the same prediction at fixed parameters, although training on multi-view inputs can change those parameters.

[The Lean proof](../../../research/formal/AnswerAddress.lean) covers finite positive measures, normalization, pooling, this sufficient condition and the identity at both endpoints. [Kernel output](kernel.json) records all nine declarations. The proof accepts the nonnegative square roots as inputs. It makes no assumption about the empirical quality of the evidence estimates. [Numerical tests](../../../tests/test_addressed_reader.py) independently flatten the branches, compare their masses, exercise absent branches and refusals and check the derivative at the two endpoints in the implemented network.
