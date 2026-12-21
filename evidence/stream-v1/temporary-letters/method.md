# Two pictures determine a relative score

[Comparison](protocol.md) · [Lean module](../../../research/formal/TemporaryLetters.lean) · [Kernel check](proof.json) · [Detector](../ink-in-context/method.md)

## How the second reading changes the information

Suppose we ask which unknown drawing in a printed sentence occupies the role named in a question. The pen can return any of $n$ original, anonymous crops. Reading a temporary A on the page and choosing its address use different faculties. A writer may also simply prefer to begin an answer with A. What can two observations separate?

Number occurrences in reading order starting at zero. Put letter $i$ at occurrence $i$ on the first print. Put letter $i+1$ there on the second, with indices modulo $n$. In each reading score the **letters**, before any free text. Let $a_j,b_j$ be the two scores of letter $j$. Under an additive model with occurrence values $v$, letter effects $\beta$ and view offsets $c$,

$$
a_j = v_j + \beta_j + c_0,\qquad b_j = v_{j-1} + \beta_j + c_1.
$$

One observation fits any proposed $v$ by changing $\beta$. With two observations, each orbit of the renaming still admits a separate constant. A single cycle connects the entire page. The contrasts are

$$
d_i=b_{i+1}-a_{i+1}, \qquad
\hat v_k=k\bar d-\sum_{i<k}d_i .
$$

Here $\bar d$ is the mean over the cycle. Telescoping gives $\hat v_k=v_k-v_0$. Adding arbitrary letter effects common to both readings, or separate whole-view constants, leaves **every** recovered value unchanged even on nonadditive observations. Thus subtracting a log normalizer for each reading has no effect. The same argument cannot remove a preference for the first position on a line. A fixed function of the position has exactly the form of a genuine occurrence value.

As a numerical example take the site scores $(0,3,1)$ and a bonus of five on A. The two vectors in letter order are $(5,3,1)$ and $(6,0,3)$. A wins both individual readings. The differences in edge order are $(-3,2,1)$. The integrated scores $(0,3,1)$ recover the second site.

## Departures from additivity

For arbitrary data $\hat v$ is the least-squares potential on a ring. If $w$ is any closed perturbation, the change in $\sum_i[d_i-(\hat v_i-\hat v_{i+1})]^2$ is exactly $\sum_i(w_i-w_{i+1})^2$. There is a physical interpretation. A uniform circulation is orthogonal to all potential differences. Subtract the mean circulation, then integrate once. Zero extra cost forces a constant perturbation. This identity gives a unique anchored fit even when the observations are inconsistent. For **two** sites it gives the same contrast as averaging every assignment, regardless of nonadditivity.

Let each edge also contain an error in $[-\epsilon,\epsilon]$. On any arc of $k$ edges, let the sums on that arc and the complement be $A,B$. The recovered contrast error is

$$
(k/n)B-((n-k)/n)A,\qquad |\mathrm{error}|\le 2k(n-k)\epsilon/n.
$$

Opposite constant errors on the arcs attain this bound. A strict true preference wider than the relevant bound survives. Squaring and summing the coefficients gives $k(n-k)/n$, the resistance of two unit-edge paths in parallel. Independent edge errors of equal variance thus produce unequal contrast variances when $n>3$. Equal-sized symbols do not guarantee equal reliability of a decision. A full balanced reading exposes each site to all letters. The two-view saving can have a statistical cost.

The [20 formal results](proof.json) cover the ambiguity, exact integration, closed-loop identity, nuisance invariance, error bound in terms of arc sums, attainment, squared coefficients and ranking implications. They make no assumption that an actual vision model obeys the additive law. A model can change its interpretation of surrounding print when a letter changes. With two views there are enough free parameters to fit arbitrary scores. The residual after fitting the two views cannot diagnose that interaction. The additional rotations provide separate observations when $n>2$.

## Implementation

Apply the previous detector independently on each original page and retain its complete proposals, at most 12. Derive the centres of the previous common frames, independent of neighbouring content where the erase-and-frame geometry is identical. Recompute the common gaps from surviving ink. Replace each proposed occurrence on a copy with a red square and white capital chosen from A through L. Fit the square inside its share of the gap and the printed band. Never use the replacement pixels as the answer. The background visible beyond the erased rectangles stays in the picture. A bad crop can leave residual ink.

Use a 1,280-position upper budget for the renamed page. Share that visual prefix across questions, never a suffix. Read each question once with its exact spelling recovered from its glyphs and once with up to 384 visual positions for the rendered question. Give each reading a fixed instruction explaining the local code and specifying a one-letter answer, with the same available alphabet for all rotations. Measure the unnormalised first decision for every allowed letter. Log the unconstrained first decision separately. For a typed question that cannot be spelled back reversibly, retain a failure in the comparison. In the user interface a question with an unencoded mark always uses its picture.

For $n$ sites the two-reading method needs $\min(n,2)$ prints. The full comparison uses $n$ prints. Preserve each score exactly as a finite binary number. Multiply the integrated values by $n$ after mapping the scores to integers with a common power-of-two denominator. Use exact integer arithmetic for comparisons and record all maximal addresses. Resolve ties by reading order. Decode the winning first-print letter as a single glyph, read it back and recover the selected physical address. Verify the final stream against the **original** rectangle. An empty alphabet emits the empty stream with an abstention flag.

At scoring, independently solve the ring with rational arithmetic. For three or more occurrences also predict the later, **unfitted** readings. Set the predicted score at site $i$ tagged $j$ to $\hat v_i + a_j-\hat v_j$. Remove the mean difference for each view and measure the root mean squared residual. This diagnostic cannot establish accuracy. Time the first arrangement and first question of the prespecified 32 prints as separate single requests including the detector, projection and feedback. Cycle the order of the three budgets by print index. Include both question paths.
