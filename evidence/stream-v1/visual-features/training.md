# Can the optical layer learn context?

[Reading experiment](protocol.md) · [Line model](learning.md) · [Printing coverage](coverage.json) · [Visual targets](target.json)

We trained the camera to tell where a glyph lies on the line and which reference measurements it resembles. Its 671,813 learned parameters include the spatial and shape heads. An additional 209,088 parameters predicted the context of covered marks during training only. Inferring the original glyph uses all 28,534 distinct reference vectors. A crop with an uncertain identification can still supply visible ink.

The reference encoder gave a 256-component contextual vector for each of 2,885,942 visible training positions. Subtracting each shape's mean left 19.92% of the squared magnitude. The three independent class checks reproduced the centred, normalized targets within 0.000123 per coordinate after half-precision storage. These vectors can reflect position and neighbours as well as meaning.

The three cameras began with identical weights, training order, masked positions and random-number states. A full pass contained 184,800 real lines and 26,400 additional lines of shuffled reference glyphs. Training alternated between two printings. Each 24-pass run included 77,666,064 positions from real lines and 6,336,000 from reference coverage. Of 9,448,410 hidden sites, 8,650,103 contributed context predictions.

| Training run | Context loss | Shape loss | Fit seconds | Peak allocated MiB | Board kJ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [joint](joint.json) | 0.3822 | 0.0572 | 321.42 | 7577 | 83.8 |
| [blocked](blocked.json) | 0.4104 | 0.0556 | 323.05 | 7577 | 83.5 |
| [rotated](rotated.json) | 0.9507 | 0.0563 | 326.39 | 7577 | 84.6 |

Losses are means over the final pass. The context loss uses one minus the cosine with the training target. Shape loss measures alignment to the visual reference on uncovered positions. Each run used one RTX 4090 D and one host thread. Energy is the change in the whole-board counter over the recorded interval. It excludes the host and preparation. Lower context loss alone cannot establish a change in reading accuracy.
