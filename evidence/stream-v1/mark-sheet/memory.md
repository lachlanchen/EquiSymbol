# What to remember about a page

The reader has two uses for a visible letter. It can return the letter's original ink in an answer. It can also use the letter's likely identity to compare the page with a question. The original photograph and its boxes remain available for the first use. What additional state suffices for the second?

## A sufficient measurement

For a non-gap mark let $k$ be its projected key. The reader compares it with a bank of $N$ keys $a_i$ using scores $z_i=s\langle k,a_i\rangle$. To answer a future equality query about a registered mark $j$, retain the key, the peak $u$, and $D=\sum_i\exp(z_i-u)$. Then compute

$$
p_j=\frac{\exp(s\langle k,a_j\rangle-u)}{D}.
$$

Keep the identity of the first winning class for the reading network. The visible proposal uses the same display threshold and gap rule as before. The winner has confidence $1/D$. An unknown question mark gets zero agreement, even with a visible gap. A known gap on the page agrees only with a known gap in the question. Repeated positions in a question have separate addresses but only one identity in the normalizer.

The direct conversation reader uses the embedding of the winning identity. It also uses the vector of agreements. No later function of that reader uses the mean embedding $\sum_i p_i v_i$ calculated by the earlier general-purpose camera. Omitting it and its partial sums preserves these inputs. A different decoder that actually uses the mean would require a separate argument. For a second question with $m$ distinct marks, the gallery work at each page position falls from scoring $N$ identities to at most $m+1$ dot products. This comparison excludes the language model and reading the question itself.

## A necessary distinction

Choose any anchor identity $a$. Two optical score vectors answer every possible equality query identically if and only if

$$
z_i-z_a = w_i-w_a \qquad \text{for every }i.
$$

Necessity follows from $\exp(z_i-z_a)=p_i/p_a$. For sufficiency, subtract the anchor from every score before normalizing. Thus any code that supports every such query exactly must separate two marks when even one score difference changes. A single winning character loses this information. For example, two possible ink keys can both favour the same character with different odds. No specific minimum byte count follows. When a task can ask about only part of the alphabet the necessity statement is correspondingly narrower.

For a deterministic reader the state may include every earlier question, reply and estimated position. Agreement of the current features at a common state implies agreement of the next state, even when future questions are chosen from earlier replies. Induction gives agreement of the whole sequence. This argument covers a fixed photograph. A new photographed page requires a new sequence.

Eight [Lean statements](../../../research/formal/MarkSheet.lean) establish the positive normalizer, shift and ratio identities, the equivalence and its necessity for a code, feature recovery and deterministic state evolution. The [kernel report](kernel.json) lists the axioms. The statements concern real arithmetic. The [serving code](../../../equisymbol/mark_sheet.py) also retains the CPU class block size, score and sum order, first-winner convention, question deduplication and final matrix shapes. Whether the processor gives identical bits in this implementation is a separate experimental question.
