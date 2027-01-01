# What must a visual reader keep?

Two historical forms of [樊](../evidence/stream-v1/reopened-answers/) have the same spelling. If only those two spellings survive, how can the reader show which drawing came first? A second problem arises when the reader can reproduce the shapes exactly but chooses the wrong one.

These eleven Lean files follow a mark from the input to the displayed answer. Each statement concerns a specific model of an operation. The links beside it give the separate measurements on trained readers.

## Keep a symbol distinct

Take all $2^n$ binary words. For a word $a$ and each possible $k$, send the pair of signs $((-1)^{a\cdot k},-(-1)^{a\cdot k})$. The two wires balance every symbol. Distinct symbols differ in exactly $2^n$ signs. At $n=14$ correlation decoding therefore tolerates 8,191 arbitrary sign errors. At 8,192 there can be a tie.

That protection costs space. In Euclidean dimension $d$ there can be at most $d+1$ mutually equidistant points with positive separation. A learned 640-dimensional layer cannot have this geometry for all 16,384 symbols. Splitting off the 12,288 rarer rows into 320 coefficients per row and one shared 320 by 640 projection saves 3,727,360 learned scalars in that table. This is a separate decision from the optional code, which needs 4,096 bytes per symbol when packed. A conventional 14-bit address fits in two bytes. Equal distances impose no rule about how often the language model should produce each symbol.

[Code and correction radius](../research/formal/StreamCode.lean) · [Dimension and table size](../research/formal/StreamDimension.lean) · [Measurements](../evidence/stream-v1/theory/)

## Reopen a picture

A proposal $p$ determines what a reader will select for each possible question. Let $R(p)$ contain the positions any of those questions can reveal. Suppose every source position can independently hold any mark from a finite set $G$, and different proposals give different decision functions. Then the fewest possible states for exact replay, including the quoted ink, is

$$
\sum_p |G|^{|R(p)|}.
$$

Keep the proposal and the marks at reachable positions. This suffices. Conversely, a question can expose any disagreement on a reachable mark. If the application lets a reader inspect every position, all ink is reachable. The formula counts distinguishable states in this setting. It gives no minimum file size for a particular photograph.

[Proof](../research/formal/ReadingAgain.lean) · [All 26 replies reproduced, nine exact and located](../evidence/stream-v1/paired-stream/)

## Ask for two things together

A drawing can be the right shape from the wrong entry. Suppose a set of checked positions all refer to the requested head and carry total probability $s$, and the requested sequence has probability $t$ under the same law. At least $s+t-1$ belongs to both events. If $s+t>1.5$, their intersection beats every disjoint alternative. The bound holds even when the two events depend on one another. The guarantee concerns probability in the model. It cannot certify that the source label is correct.

[Joint decision](../research/formal/PointAndRead.lean) · [Drawing order in two languages](../evidence/stream-v1/point-and-read/)

## Reuse attention

Fix the page, wording and local features. Let $x_a(i)$ be the score of reply $a$ if all previous attention falls on position $i$. The score under an attention distribution is a weighted average of these scores. Thus $a$ remains among the best replies under **every** distribution exactly when it beats or ties every rival at **each** position. One failing position gives a concrete counterexample. This test allows ties, which can still matter for the final choice.

[Linear score criterion](../research/formal/TurnAttention.lean) · [Application to follow-up questions](../evidence/stream-v1/turn-memory/stability.md)

## Check the reason for a number

Several calculations may yield the same number. Let $a>0$ be the probability assigned to the $k$ actions with the right operator and operands, and let $b$ be the mass of the other actions producing that number. Requiring the calculation as well as the result adds $\log(1+b/a)$ to the loss in nats. If $a>kb$, at least one compatible action has more probability than **all** the incompatible ones together. The highest-probability explanation for that number must then be compatible. A correct result by itself gives no such guarantee.

[Loss and decision rule](../research/formal/ReadingQuantities.lean) · [What the numerical experiment measures](../evidence/stream-v1/reading-quantities/law.md)

## Carry an answer across a page boundary

If an answer consists of $m$ marks, insert those marks intact after $j$ new ones. The half-open interval $[j,j+m)$ recovers the answer, including drawings with no spelling. The receiving reader can still ignore those marks. Hold its page and surrounding question fixed. Suppose two ways of making the inserted strip yield distributions $p$ and $q$ over the strips, with a separate outcome for failure. Let $k(x)$ be the receiver’s chance of a correct answer after strip $x$. Then

$$
\left|\sum_x (p(x)-q(x)) k(x)\right| \leq
(\max_x k(x)-\min_x k(x))\,\frac{1}{2}\sum_x |p(x)-q(x)|.
$$

Subtract the minimum of $k$ and collect the positive differences. Even two always-distinct strips cannot change correctness if the receiver gives each the same chance of success. That is why [the two-page study](../evidence/stream-v1/answer-bridge/) measures both exact answers and exchanges the inserted strip.

[Proofs of recovery, sensitivity and a failure of forced choice](../research/formal/AnswerBridge.lean) · [What each statement assumes](../evidence/stream-v1/answer-bridge/law.md)

## How much can the model change and still give the same answer?

A reader gives two possible quotations probabilities 0.6 and 0.3 and puts 0.1 on a third outcome. Suppose all three have the same decision cost. The closest distribution in forward relative entropy that lets a rival catch up is $(0.45,0.45,0.1)$. The cost of reaching this tie is

$$
0.6\log(0.6/0.45)+0.3\log(0.3/0.45)\simeq 0.051\ \text{nats}.
$$

Any smaller change preserves the first choice. In the application, refusal has its own multiplier. We compare the winner to each rival with these multipliers fixed. Calculations that yield the same number share an outcome. A guarantee about the number still allows the reader to switch from copying a printed 5 to adding 2 and 3. To see what changed, keep the addresses of the operands as well.

[Proof](../research/formal/RetainedActions.lean) · [Weighted decision and its limits](../evidence/stream-v1/retained-actions/law.md) · [Eight checked statements](../evidence/stream-v1/retained-actions/kernel.json)

## What comes through the inserted strip?

Keep the recipient page and question fixed. Choose between two actual first replies with equal probability. A deterministic reader transmits one bit about this choice if its output packets differ and zero bits if they coincide. If two spellings or images merge at a later stage, the bit can disappear. Measuring which fact the answer names helps distinguish a meaningful switch from a change between two errors.

[Finite information loss and equality conditions](../research/formal/CarriedFacts.lean) · [Why an incorrect answer can carry one bit](../evidence/stream-v1/carried-answer/law.md) · [Nine checked statements](../evidence/stream-v1/carried-answer/kernel.json)

## How far can the answer reach?

A 4,096-mark page contains 8,390,656 possible continuous answers. The local selector learned a joint score for widths through 96. In the extension a nonnegative crossing charge separates each longer score into a start and an end term. Two prefix computations yield the total mass and a maximizing witness. Once two starts are both eligible for a wide ending, a later ending cannot reverse their order.

[Lean derivation](../research/formal/LongQuotes.lean) · [Cost and limitation](../evidence/stream-v1/notice-lessons/law.md) · [Ten checked statements](../evidence/stream-v1/notice-lessons/kernel.json)

## Can the question alone explain a two-page answer?

Suppose a page has two possible facts $x,y$, one about subject $u$ and one about $v$. Keep the page fixed. Write $z(u,p)$ for the log ratio of the probabilities of copying the indicated places for $x$ and $y$ when the subject is $u$ and the question is $p$. Give the two subjects their usual questions, then exchange just the questions. The margins are

$$
a=z(u,p)-z(v,q), \qquad b=z(u,q)-z(v,p).
$$

A reader that ignores the inserted name has $a=-b$. For $\ell(t)=\ln(1+\exp(-t))$ its average penalty is at least one bit, or $\ln 2$ in natural units. At fixed weights the mean penalty equals

$$
\ell((a+b)/2)+\tfrac12\ln\left(1+
 \left[\frac{e^{-a/2}-e^{-b/2}}{1+e^{-(a+b)/2}}\right]^2\right).
$$

The last term vanishes exactly when both margins agree. Going below one bit requires the subject to move the odds in the right direction for at least one of the two questions. That condition is weak. In the order $(u,p),(u,q),(v,p),(v,q)$, take log odds $m+1,3m+1,2m+1,1$ for any $m>0$. Both margins equal $m$, but the reader always prefers $x$. This is why the evaluation asks for the actual answer to each question and checks both answers after exchanging the inserted strips. During training the two updates can occur at different weights.

[Proof and counterexample](../research/formal/CrossedLessons.lean) · [Controlled teaching comparison](../evidence/stream-v1/crossed-lessons/protocol.md) · [How to measure the margins](../evidence/stream-v1/crossed-lessons/mechanism.md)

## What can learning the endpoints guarantee?

Suppose the requested strip appears twice. A longer answer might start at the first copy and end at the second. Count it once among the wrong answers, even though it competes at both ends.

Write $z>0$ for the sum of the masses of all correct occurrences. Group the wrong strips by which correct endpoints they share. Let $a$ count mass sharing only a start, $b$ only an end and $c$ both. The extra training loss is

$$L=\\tfrac12\\left(\\log\\frac{z+a+c}{z}+\\log\\frac{z+b+c}{z}\\right).$$

Expanding the product gives $e^{2L}z^2=z(z+a+b+c)+zc+(a+c)(b+c)$. The two remaining terms are nonnegative. Thus the wrong mass in this union is at most $(e^{2L}-1)z$. Below half a natural log of two, the correct occurrences together outweigh all these rivals combined. At the threshold a single rival sharing only the start can tie.

This is a local guarantee about total mass. A different passage sharing neither endpoint can win by any factor even at zero extra loss. That is why the [training comparison](../evidence/stream-v1/quote-ends/protocol.md) retains the likelihood of the complete answer and scores both steps of a reading.

[Lean proof](../research/formal/QuoteEnds.lean) · [Kernel check](../evidence/stream-v1/quote-ends/kernel.json)

## When is a second look useful?

A line reader pays $d_i$ to name a sign $i$. It chooses $a$. An independent view of the crop adds an integer cost $r_i$ between zero and $B$ inclusive. If a tie leaves the original choice in place, the crop can be skipped for **every** such view exactly when

$$
d_i-d_a \ge B \quad\hbox{for every }i\ne a .
$$

The largest possible improvement over $a$ is $B$. Conversely, if any competing cost falls inside that radius, charging $B$ only to $a$ makes the old decision lose. This witness uses the bound alone. A particular encoder might never produce it. If the original loses strictly, the shortlist inside the radius contains **every** new minimum. That fact lets the reader omit the extra neural calculation at confident sites and still resolve ties at the others.

A larger weight on the crop need not yield more edits. Take two base costs $(0,2)$ and crop penalties $(8,4)$, multiply the latter by a strength and cap the products at ten. Increasing the strength from zero to one to two gives $(0,2)$, $(8,6)$ and $(10,10)$. The first reading wins, loses, then wins the tie. We compare all 17 strengths on the training strips.

[Proof and witness](../research/formal/LocalGlance.lean) · [Second look at a printed sign](../evidence/stream-v1/local-glance/protocol.md)

## When should a reader ask for a check?

For a proposed quotation fix what the reader knows about its position. Let $p_i$ be the chance of exact credit given one further observation $i$ of its ink. Write $m$ for the average of $p_i$ under the conditional distribution of the observations. Suppose the old score is $a$ and the new score is $b_i$. For the binary outcome $Y$, the gain in mean squared prediction error is

$$
\mathbb E[(Y-a)^2-(Y-b_i)^2]
=\mathbb E[(p_i-m)^2]+(a-m)^2-\mathbb E[(b_i-p_i)^2].
$$

The value of seeing the marks depends on how much they can change the conditional probability and how accurately the model learns that change. Better scores can still lead to worse decisions. If a correct answer earns one point, an error costs four and review earns zero, the break-even probability is 0.80. At a true probability of 0.79, a score of 0.81 is closer than 0.70 but prompts the user to accept an answer with an expected loss of 0.05 points. Report both the quality of the score and the consequences of using it.

[Squared loss and decision bound](../research/formal/InkConfidence.lean) · [Check a proposed answer on an original scan](../evidence/stream-v1/ink-confidence/protocol.md)

## Can a thicker stroke erase a character?

The [style experiment](../evidence/stream-v1/ink-pressure/protocol.md) changes a glyph before shrinking it to a line. A horizontal pass replaces the value at pixel $i$ by

$$y_i=(1-a_i)x_i+a_i\max_{j\in N_i}x_j,\qquad 0\leq a_i<1.$$

Every neighbourhood contains its own centre. Thinning applies the same operation after reversing brightness. A vertical pass follows. For a fixed pen, each pass keeps a uniform input error within its original bound. More surprisingly, **the original real-valued image is uniquely recoverable**, even when the maximum receives almost all the weight.

Here is the inverse. Start each upper bound at $u_i=y_i$. Recover a pixel with the largest remaining bound. When a neighbour $j$ becomes known, lower the bound to the smaller of its current value and $(y_i-a_i x_j)/(1-a_i)$. Why can we recover the largest bound exactly? If the local maximum has already been read, its inequality is tight. Otherwise every unread value is at most the chosen bound. Any strictly smaller centre would give an observation below the bound. The Lean proof checks this step and the injectivity of both passes. [Exact arithmetic checks](../tests/test_pen_inverse.py) recover every four-pixel input and weight assignment on two three-value grids (6,561 pairs).

There are two limits. With both pixels in each neighbourhood, the inputs $(0,4)$ at weight $3/4$ and $(2,4)$ at weight $1/2$ both give $(3,4)$. A reader generally does not know the pen. Even with a known weight of $3/4$, rounding $(0.75,1)$ to bytes erases the difference between the inputs $(0,1)$ and $(1,1)$. The result covers neither the camera's resizing nor recognition under an unknown style.

[Lean proof](../research/formal/InkPressure.lean) · [Kernel check](../evidence/stream-v1/ink-pressure/kernel.json)

## Can another occurrence resolve a reading?

Suppose several marks have the same binary shape. Site $i$ has integer cost $g_i(x)$ above its cheapest reading. Pick a shared name $h$ and allow any site to dissent at cost $C>0$. For that site the cheapest choice costs $\min(g_i(h),C)$. It can accept $h$ or keep its own best reading and pay $C$. We keep the local reading at equality.

For a group of $n$ marks the total cost is therefore

$$ nC - \sum_i \max\{0,C-g_i(h)\}. $$

An absent name earns zero. In a nonempty group some name earns at least $C$, so the positive entries alone suffice to recover **all** optimal shared names. A lead greater than $C$ survives one more observation of arbitrary quality. Equality can create a tie. The [implementation](../equisymbol/repeated_shapes.py) leaves every site unchanged if several names finish first. This conservative fallback can differ from an optimal joint assignment. Identical shapes can carry different meanings, and several occurrences may all be misread in the same way.

[Lean proof](../research/formal/RepeatedShapes.lean) · [Kernel check](../evidence/stream-v1/repeated-shapes/kernel.json) · [Checks against enumeration](../tests/test_repeated_shapes.py)

## Check the statements

From the repository root, use Lean 4.12.0 and the built mathlib project pinned in [the code check](../evidence/stream-v1/theory/code.json). On the training workstation the checker locates the adjacent ILM project automatically. Elsewhere, set `--lean` and `--mathlib-project` explicitly.

```sh
python -m research.check_stream_theory StreamCode StreamDimension ReadingAgain \
    PointAndRead TurnAttention ReadingQuantities AnswerBridge RetainedActions CarriedFacts LongQuotes CrossedLessons \
    QuoteEnds LocalGlance InkConfidence InkPressure RepeatedShapes
```

The checker asks Lean for the dependencies of 148 declarations and permits only propositional extensionality, classical choice and quotient soundness. It checks the stated mathematics. The [application guide](reading.md) shows how to test the reader on actual files.
