# How much can a temporary symbol express?

[Derivation checked in Lean](../../../research/formal/PageFrame.lean) · [Axioms](proof.json) · [Writer](../../../equisymbol/visual_dialogue/page_alphabet.py) · [Experiment](protocol.md)

A page offers $n$ visible drawings. The writing layer has two jobs. It must keep their addresses distinct and it must assign a preference to each drawing. The address of a drawing needs to survive only while this page is in use. This makes the relevant dimension $n-1$ even if the collection contains millions of images.

## The page has its own frame

Write $C=I-\mathbf1\mathbf1^\top/n$ and let the rows of $H$ be an orthonormal basis for the space perpendicular to the constant vector. For a full contrast rank input $F$, set

$$R(F)=H^\top [(HF)(HF)^\top]^{-1/2}HF.$$

Multiplication gives $R(F)R(F)^\top=C$. We first apply this construction to the frozen output rows of the legal printed digits to obtain $U$. The picture contributes vectors $F$ pooled by overlap with the printed rows. The second application, $V=R(F(I-U^\top U))$, removes the span of $U$, leaving $VU^\top=0$. For one choice no contrast is needed. A singular visual factor or failed numerical orthogonality check uses $U$ alone and counts a fallback.

Consider $Z=aU+bV$ with $a^2+b^2=1$. In exact arithmetic $ZZ^\top=C$, so different symbols have squared distance two. A swap of the visual row alone moves the code by squared distance $2b^2$. A swap of the printed address alone moves it by $2a^2$. The greatest attainable smaller sensitivity is one, achieved by equal weighting. This is a symmetry criterion for choosing a mixture. It says nothing about how much the trained writer trusts a drawing. The shift control permutes only the visual rows of the frame.

## Every relative preference has a least-energy representative

For any zero-sum vector $r$ of changes to the picture logits, set $q=Z^\top r$. Then $Zq=r$ and $\|q\|^2=\|r\|^2$. For any other $h$ such that $Zh=r$, the residual $h-q$ is orthogonal to $q$. Consequently

$$\|h\|^2=\|r\|^2+\|h-q\|^2.$$

Thus $q$ is the unique minimum-norm solution. A constant in the logits drops out of softmax. Any desired strictly positive distribution on drawings can therefore be reached at the address interface by centering its log probabilities minus the digit logits. The learned rank-64 map must still predict the right query on each page, using one set of weights for all pages.

## Choice of medium

Let $d_i$ be the unnormalised positive weights for printed digits on the page and $g$ the scalar picture gate. The printed weights become $(1-g)d_i$. The pictured weights are $g(\sum d_i)p_j$, where $p$ is the distribution on drawings after adding the relative preferences. The two sums still add to $\sum d_i$. All other legal actions retain their old weights. This protects the probability of ordinary non-digit tokens and both stops **at this hidden state**. A new emitted glyph changes the next hidden state, so there is no such assertion for the rest of a response.

The Lean theorems prove the mixture, distances, balance, exact recovery, energy decomposition and mass identities conditional on the stated Gram and probability hypotheses. Numerical checks cover the construction of polar factors, rounding, rank loss, masking and gradients. [Earlier results](../../../research/formal/PageAlphabet.lean) separately describe the conditions for an entire sequence to survive renumbering. A reader can fail those conditions even when its symbols are equally spaced.
