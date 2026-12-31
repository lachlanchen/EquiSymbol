# The same camera with fewer coordinates per sign

[Design](protocol.md) · [Model](../../../equisymbol/side_predictor.py) · [Camera](../../../equisymbol/side_camera.py) · [Nine Lean statements](../../../research/formal/SidePredictor.lean) · [Kernel result](kernel.json) · [Executable checks](../../../tests/test_two_sided_ink.py)

## Factor the projection

Let aᵢ and bⱼ be rows in two orthonormal Walsh matrices of orders 128 and 64. The inner product between aᵢ ⊗ bⱼ and aₖ ⊗ bₗ factors as ⟨aᵢ,aₖ⟩ ⟨bⱼ,bₗ⟩. Different grid addresses therefore have inner product zero and Euclidean distance √2. The frame names the cells uniformly before learning. It places no restriction on how frequently the reader chooses a cell.

A channel of the full projection has coefficient matrix W and yields aᵢ W bⱼᵀ. Restrict W to an outer product u vᵀ. That channel now yields ⟨aᵢ,u⟩ ⟨bⱼ,v⟩. Training 192 channels takes 192 × (128 + 64) = 36,864 coefficients compared with 192 × 128 × 64 = 1,572,864. This ratio concerns **one tied map**. Both readers still have attention layers, an optical network, a camera dictionary, a language reader and an output vocabulary. A prepared reader caches the same size of projected table in both cases.

There is a price. An outer product on two rows and columns obeys W₁₁ W₂₂ = W₁₂ W₂₁. Even an approximation to a two-by-two identity with all four absolute errors strictly below 1/2 is impossible. The same argument applies to the projected table on one channel. Combining many channels permits a nonseparable distribution over glyphs. Distances in the learned space can change.

## Withhold the current mark

The first state in either direction sees a learned boundary. At position i the forward lane can see observations strictly before i. The reverse lane can see observations strictly after i. The directions share parameters. Their states first meet after the last causal attention block. Changing only observation i leaves both inputs to the final prediction at i unchanged. The Lean statement assumes these two information restrictions. The implementation test changes each observation separately, including a gap, and checks its corresponding score against the untouched score. It also checks for an effect elsewhere.

The camera has overlapping receptive fields. The original ink at i can therefore affect what the camera proposed at other sites. The withheld variable is the discrete proposal at i. The sensor is not blind to a patch of the photograph.

## Keep a bound on corrections

Measure every loss in 1/4096 nat. The camera's row and column losses are nonnegative and sum to zero at its first proposal. The added conditional cost is nonnegative and costs at most 24,576 units. Every global minimizer must consequently belong to the set of candidates whose camera costs sum to at most 24,576. Keep equality. The implementation checks the smaller rectangle on the axes first and then the sum. The fixture compares the resulting decision with all possible grid addresses, including ties. The experiment compares again on real strips.

If two real scores each change by at most ε, their strict order persists whenever their original separation exceeds 2ε. The statement alone gives no upper bound on the score changes caused by replacing an unrestricted learned map with a factorized one. That requires measurement.
