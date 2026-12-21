# How many answers can a shared error explain?

[Design and controls](protocol.md) · [Lean 4 proof](../../../research/formal/CheckedAnswers.lean) · [Audited declarations](proof.json)

A single photograph appears with a printed question and a typed one. A setting of the model gives one answer for each presentation. The marks of a complete answer must agree exactly. Let $U_v(a)$ be the set of settings that issued answer $a$ in presentation $v$. Incomplete answers belong to no set.

Suppose the question may be corrupted in a whole presentation, or the adaptation may induce a systematic error across presentations. Allow **both** faults. An answer retains a witness after discarding all but any one presentation and up to $t$ of the settings precisely when

$$
\min_v |U_v(a)|>t .
$$

If this fails in a presentation, keep only that presentation and discard its supporting settings. Conversely, take any remaining presentation. The discarded settings cannot contain its entire support. This proves necessity and sufficiency for any nonempty collection of views. The theorem concerns witnesses to the original response. It does not guarantee a new majority after the deletion.

If every issued reply outside the spoiled rows and columns is correct, a surviving witness is correct. That premise is substantial. In particular, all settings use the same original pixels and the same pretrained model. A single shared defect could cause all six answers to agree on a mistake. The numerical study counts such cases.

## Stopping

With at most $2t+1$ settings, two different answers cannot each have more than $t$ witnesses on one presentation because their supporting sets are disjoint. After $m$ readings of a view of size $n$, a word seen $k$ times can finish with any count from $k$ to $k+n-m$. A never-seen reply starts with $k=0$. Use these lower and upper bounds to commit or stop early. In the second view any answer except the one from the first view is already ineligible.

Here $t=1$ and $n=3$. The first two matching, complete answers can settle the first view. Two missing replies end the check as a rejection. After two different nonempty answers the last reading can still complete either. In the second presentation, stop as soon as two votes favour the first answer or two oppose it. The Lean proof establishes that extending a partial record cannot reverse an early decision reached by these bounds. It assumes the same remaining replies. Rebatching or running a numerical kernel twice can affect a reply independently of the stopping logic.

## What can the experiment identify?

A rule that accepts four matching replies out of six can also admit a $3+1$ split. The crossed rule rejects exactly the $3+1$ and $1+3$ patterns among these accepted answers. Every retained answer stays the same. If $m$ of $N$ cases are removed with total consensus credit $s$, giving review zero and a reply of credit $x$ value $5x-4$ changes mean value by $(4m-5s)/N$. Thus the direction at this cost depends entirely on whether removed answers average below 80% credit. The risk of confident shared mistakes and the loss of correct answers to review remain separate outcomes.
