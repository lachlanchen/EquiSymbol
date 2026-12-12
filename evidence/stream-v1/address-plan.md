# Refer back to glyphs without enlarging the vocabulary

The [earlier passage comparison](../native-grounded-v1/reading/README.md) exposed a gap between recognizing a correct answer and generating it. An uncommon name may span several symbol addresses. It can be in an image, a question or a reference. The next-token model should be able to reproduce that address while it decides what to say.

## Learning rule

Compare ordinary next-token training with one additional attention head of width 64. A learned query and key at the final normalized decoder states give one score for each eligible past symbol. Only the contents of the user, picture and source roles are eligible. Role delimiters, prior answers and future tokens have no address. Every training episode has its own attention boundary and rotary origin. Use a scalar sigmoid on the current state to assign probability to the address route. Set that probability to zero when there is no eligible address.

The probability of a surface symbol is the sum of its ordinary vocabulary probability, multiplied by one minus the gate, and the total normalized attention received by **all** equal source symbols, multiplied by the gate. Repetition is significant. The next step observes only the emitted surface. The decoder never feeds back the winning route. If a symbol can arise in two ways, its reported source share is a conditional route probability. It does not establish that a source is reliable or that the model understood it.

This is a causal adaptation of the [pointer-generator](https://aclanthology.org/P17-1099/) to one shared sequence of byte-aligned glyphs. It uses the existing compressed readout and adds 82,561 trainable scalars at width 640. The symbolic zero-input distribution remains uniform when there are no addresses. A copy gate changes that distribution when a source is present.

## Comparison

Branch from a shared supervised checkpoint. Keep both branches' source and target order, training tokens, loss mask and number of updates the same. One branch minimizes ordinary cross entropy. For the other use four parts cross entropy of the normalized mixture and one part cross entropy of the underlying generator. Evaluate the latter branch with and without the gate. Compare retrieval, short answers, free generation, unconditioned text, dialogue, translation and visual inputs independently. Never let a known answer choose between routes. Fix the training schedule and selection criteria before fitting. Use development data to choose the production weights. Report test results after the decision.

Check the implementation on enumerated routes, duplicate keys, ineligible targets, unseen bytes, empty evidence, independent packed gradients and the actual cached causal decoder. Retain the token-level posterior contributions for inspection, along with the original addressable inputs and the complete response.
