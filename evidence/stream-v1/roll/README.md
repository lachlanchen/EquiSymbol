# Reading a tilted strip

A line rotated through a quarter-turn can look like several drawings stacked vertically. Among 728 perturbed development inputs, the existing model selected the historical path 116 times, including 79 single signs. We estimated camera roll **before** committing to a particular reader. The selected version reduced those decisions to 26. It requires strong evidence from three or more print events before replacing the usual route.

| Method on the perturbed strip | Correct orientation | Whole text | Character error |
| --- | ---: | ---: | ---: |
| [Original joint reader](dev-joint.json) | 579 | 284 | 31.27% |
| Original with known rotation removed | 728 | 282 | 16.19% |
| [Straighten after historical routing](concentration-comparison.json) | 603 | 338 | 33.96% |
| [Straighten first](axis-comparison.json) | 697 | 466 | 8.88% |
| [Require print evidence](steady-comparison.json) | 692 | 468 | 9.64% |

The known-angle control reverses the applied rotation on a decoded JPEG. It also resamples the input a second time, with a larger paper border. Its score is a diagnostic of the entire pipeline, without the benefit of recropping. A geometric correction alone can increase false line breaks.

The first correction gained complete strings but increased total edits. The second lost 12 complete responses on [historical strips](../series/README.md), including nine on OBIMD drawings. The selected method retained those historical readings. Relative to the original tilted condition it gained 192 cases and lost eight, a net **25.27 percentage points** (95% paired development interval 21.98 to 28.71). It saved 3,779 edits over 17,473 non-space characters. Median wall time for a perturbed input was 144 ms on a single shared CPU core. On clean inputs the two readers each preserved 517/728 strings with a 7.33% character error rate.

## Method and controls

The [simulator](../../../research/stream_roll.py) applies a deterministic 3° to 12° roll, arbitrary quarter-turns, a change of illumination, blur, noise and JPEG compression to the original book, heading and reprint images. The model sees only the encoded image. The [estimator](../../../radial/glyph_roll.py) maximizes concentration along parallel candidate lines using the original ink. The [proposal](../../../radial/glyph_axis.py) corrects the field, crops around the observed ink and sends it to the learned orientation, layout and text models. The [decision](../../../radial/glyph_steady.py) requires a mean printable event score of 0.90 or higher. Event scores are model measurements, with no calibration guarantee. This path adds no trainable parameters.

The [check](../../../research/check_stream_steady.py) traversed 19,735 control inputs including original and typeset pages, sign images, constructed sequences, ordinary printed inputs and degraded controls. The two implementations share the parent code whenever the geometry test declines a proposal. In the 78 eligible controls, every returned text was unchanged. The [six fixtures](../../../tests/test_stream_roll.py) check signs of angles, quarter turns, bounds, position offsets and weak text evidence. The choice used development images, so these intervals describe that panel. They do not measure accuracy on actual mobile photographs. Several heading labels cover only the main word. Additional print in their original boxes can count as an error even when read correctly. Some other labels come from previous machine readings. See the [source plan](../roll-plan.md).
