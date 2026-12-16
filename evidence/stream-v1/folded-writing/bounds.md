# What error does folding control?

[Writer protocol](protocol.md) · [Parameter inventory](inventory.md)

The eight-layer writer inherits two feed-forward maps. Halving each hidden width saves 1,179,648 parameters across those maps. The selected indices depend on the teacher weights alone. Before opening the individual channel scores, specify the following check of the initializer.

For one omitted unit let `a,b` be the rows before SiLU and before the linear multiplication, respectively, and `c` the outgoing column. For normalized hidden input `x` put `u = aᵀx`, `v = bᵀx`. The omitted vector is `c σ(u) u v`. Bound its norm by
`(α u² + β v²)/2`
for any nonnegative `α, β` with `α β ≥ ‖c‖²`. The sum over omitted units defines a positive semidefinite quadratic form. For nonzero rows the minimum trace occurs at `α = ‖c‖ ‖b‖ / ‖a‖`, `β = ‖c‖ ‖a‖ / ‖b‖`. Zero contributions may be dropped. The resulting per-channel trace is the actual ranking score `‖a‖ ‖b‖ ‖c‖`. Keeping the 512 highest scores minimizes **total trace** over choices of 512 retained units and admissible coefficients. For isotropic inputs with unit expected squared norm the mean of the envelope equals its trace divided by the dimension. On a specific input the quadratic form provides a different bound. The largest eigenvalue bounds the error per unit squared norm for the worst direction.

Read only layers 2 and 5 of the frozen Shared writer. Recompute every squared score with exact integers from the stored binary numbers. Require the production selection to lie on the correct side of the boundary for both layers, with source-order ties. Measure the omitted trace relative to all units and to retaining the first 512. Report the spectrum of the omitted form in binary64 and the ratio of its leading eigenvalue to its trace. These spectrum measurements are estimates. Check the quadratic bound on the 384 coordinate axes and 512 Gaussian directions normalized to unit length for each layer, using PCG64 with seed 602986 in layer order. Record all failures. Use one CPU, 3 GiB, no swap or GPU and at most two minutes. A mismatch invalidates the initialization claim. Preserve both the training plan and the channels in either case.

This concerns the two frozen maps at the same input. Reusing a map at another depth, changing attention, optimizing the writer or decoding an answer can introduce further error. No downstream quality conclusion follows from the trace optimum.
