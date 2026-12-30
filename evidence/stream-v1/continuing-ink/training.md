# Training materials and admission

The [two fits](method.md) have 107,399 CoQA turns and 6,395 single-section story questions per pass. The page reader is shared. Each writer adds 6,634,704 learned parameters.

* [Selection](source.json) removed two CoQA rows and five story questions for repeated source or question text. The size rule removed another 33 and nine respectively. The long-run screen found no further CoQA passages to remove. Matching long substrings cannot exclude paraphrases.
* [Projection](materials.json) matched all 704 training drawings to the transport alphabet. Both fits use 3,337,878 CoQA and 2,882,736 story target positions counting the stops and repetitions.
* [Admission](preflight.json) compared the GPU filter and its reverse against a separate binary64 recurrence for both treatments, including a 4,353-position input. Maximum relative gradient discrepancy was below 0.000001. All sampled visual windows covered each page address once. Both conditions made and discarded real updates before fitting. The longest width, answer length and largest dense batch were checked separately. The first invocation exited before reaching the model because the memory guard used the wrong Torch namespace. The GPU owner now calls the CUDA allocator directly. The earlier CPU projections are unchanged.

The terminal fits use the same initialization, order and schedule of 16,588 updates on CoQA and 3,877 on the stories. The official validation and test groups contain 920 and 919 questions, with 46 on each previously studied. The separate historical comparison has 96 questions on 48 other stories. The development and test answer file is committed by digest and stays separate until the output check. See the [protocol](protocol.md) and [proof](addresses.md).
