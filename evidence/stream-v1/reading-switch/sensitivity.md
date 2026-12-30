# How much can a change of users erase?

One service might mostly receive camera images of forms. Another might mostly receive English paragraphs. A positive average in one mixture can be negative in another. The relevant quantity is how much traffic has to move to erase an observed advantage. The following certificate uses only counts by workload. It permits arbitrary changes to their shares, including an increase in the least favorable workload.

Let \(w_i\) be benchmark shares and \(d_i\) the within-workload mean of a **paired** difference, such as the switch's stopped spelling credit minus the fixed model's credit. Use the same cases on both sides. Hold these conditional means fixed. Write \(m=\min_i d_i\) and allow new shares \(v\) with at most \(e\) moved probability, measured by \(\sum_i(w_i-v_i)_+\). For any \(a\ge0\),

\[
\sum_i v_i d_i \ \ge\ \sum_i w_i\min(d_i,m+a)-ae.
\]

To see this, subtract \(m\) from each effect. Truncation at \(a\) can only lower the new average, while moving probability changes the truncated average by at most \(ae\). The same subtraction cancels across probability distributions.

The [calculator](../../../research/reading_switch/shift.py) takes mass from the largest effects first and transfers it to a smallest one. It tries the finite set of slopes \(a=d_i-m\) and checks for equality using integer fractions. A new mixture attaining the right side proves the lower bound sharp. If the original gap is positive and some workload has a nonpositive gap, stop at the first transfer that reduces the average to zero. A matching positive slope proves every smaller shift retains a strictly positive advantage. If the original gap is nonpositive, no positive margin is claimed. If every gap is positive, the minimum already bounds all mixtures.

This calculation separates workload sensitivity from sampling uncertainty. It allows neither new tasks nor changes of difficulty within a task. It does not convert validation scores into deployment guarantees.

[Lean source](../../../research/formal/ReadingSwitch.lean) · [Kernel check](kernel.json) · [Protocol](protocol.md)

Six kernel-checked results establish the mass identity, the one-workload bound, its sum over workloads, optimality with a matching witness and the two directions of the first-loss calculation. The Python transfer routine is separate. On grids with three groups and three to eight observations, its 11,718 worst-case means agree with enumerating every distribution on the same grid. Run the checks from the repository root.

```bash
python -m research.reading_switch.shift
python research/check_stream_theory.py ReadingSwitch
```
