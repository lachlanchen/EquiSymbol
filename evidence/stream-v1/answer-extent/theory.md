# When a reader must start over

Consider a displayed answer whose sequence of visible characters is $x$. Let $y$ be the required answer after the same whitespace removal. A reader can reopen the last $d$ characters, erase any suffix in that window and keep writing. What is the smallest feasible window?

Write $k$ for the length of the longest common prefix of $x$ and $y$. The answer is

$$d_{\min}=|x|-k.$$

Everything before the window survives. If $d<|x|-k$, at least one extra character survives beyond the common prefix. If $d\geq |x|-k$, erase exactly the last $|x|-k$ characters and write the rest of $y$. This works even for an empty answer. In particular, a reader that changes **only when to stop** can extend $x$ to $y$ precisely when $x$ is a prefix of $y$. If the first characters differ, it must reopen all of $x$.

For an article with several questions and printings, take the largest required window over those readings. Counting the articles below or at a budget gives a ceiling on complete successes. This optimistic calculation ignores future action constraints and the model's ability to choose the continuation. We grant unreadable answers the smallest possible cost, zero. The comparison uses the normalized character sequence, so a decision that releases several glyphs does not count as a single character. Changing a decoder throughout its generation can also change earlier marks. The bound applies to the fixed first output as far as it is retained.

[Eight Lean results](../../../research/formal/AnswerExtent.lean) include the bounded-revision equivalence, its article ceiling, and two limits on a second reading. A deterministic reader cannot distinguish exchanging two images of the same displayed writing. Even distinct first readings are deterministic functions of the original page here, so an unrestricted function of that full input can reproduce both passes. Any advantage has to be demonstrated for the actual computational architecture.

[Kernel check](proof.json) · [Endpoint study](protocol.md) · [Writer](../../../equisymbol/visual_dialogue/answer_extent.py) · [Measurement](../../../research/answer_extent/grade.py) · [Independent count](../../../research/answer_extent/recount.py)
