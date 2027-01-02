# Controlling how long a task can disappear

Four tasks require different numbers of updates. A single concatenation exposes every task yet can end in thousands of consecutive updates to just one task. An order that preserves the individual batches and spreads them over a common clock gives a deterministic bound on that imbalance.

For a course of size \(n\), put the \(j\)th batch at \((2j+1)/(2n)\) starting at zero. Merge the four sorted lists. Resolve equal times in the order given in the [protocol](protocol.md). After any prefix ending at time \(t\), the number \(c\) of selected batches of the course satisfies \(|c-nt|\le 1/2\). The predecessor and successor midpoint inequalities prove this even part way through a tie.

Let \(N\) count all updates and \(k\) count the prefix. Write \(e_i=c_i-n_i t\). For one task of share \(p=n/N\), its discrepancy satisfies

\[
D_k=c-kp=(1-p)e-p\sum_{i\ne\text{task}}e_i,\qquad
|D_k|\le(1-p)/2+3p/2=1/2+p.
\]

The [schedule verifier](../../../research/shared_courses/interleave.py) checks every prefix with integer arithmetic. Reading has share \(7274/11559\) and worst discrepancy \(12984/11559\) batches. The corresponding numerators for translation and each calculation form are 6,642 and 7,425. A task's share refers to batches. In this experiment the worked calculation course contains 820,971 target decisions and the short answers contain 73,125, with exactly the same 1,674 batches per course.

The same bound controls a varying scalar contribution \(f_i\) evaluated on a fixed trajectory. Since \(D_0=D_N=0\), summation by parts gives

\[
\left|\sum_{i=0}^{N-1}(1_{\mathrm{task}(i)}-p)f_i\right|
 \le(1/2+p)\sum_{i=0}^{N-1}|f_{i+1}-f_i|.
\]

Take \(f_N=f_{N-1}\). A constant contribution cancels exactly. This statement concerns the linear sum on one trajectory. AdamW carries optimizer state and the gradients depend on previously visited examples. The result gives no guarantee about the optimizer's endpoint, performance on questions or robustness to changes in domain.

The [four Lean 4.12 declarations](../../../research/formal/CourseBalance.lean) prove the midpoint, four-course, summation and variation statements. The [kernel check](kernel.json) records the imports, versions and axiom dependencies. The software check covers 1,296 small four-course schedules, short and asymmetric cases, the complete training schedule and corrupt orders.
