# Separating the camera from its character table

On 2,292 calibration handwriting images, the [three-stage
representation](../shared/option.json) gave 1,545 correct readings
immediately after conversion from Faces. Continuing its training
reduced that to 1,507. Over the same continuation, historical-form
readings increased from 9,996 to 10,148 out of 13,707. Which part
of the model changed the answer?

We ran [every pairing](result.json) of four visual encoders and six
tables, always competing over all 24,956 readings. All 136,572 original
choices reproduced exactly. Counts below describe **calibration
images only**. For each starting and ending point they divide
the change in correct readings by averaging the two possible orders
of substitution. Fractional counts come from that averaging.

| Training after conversion | Material | Net | Camera | Table | Interaction |
|---|---|---:|---:|---:|---:|
| Two stages | Handwriting | −7 | −28.5 | +21.5 | +25 |
| | Brush | +21 | −33 | +54 | +10 |
| | Historical | +202 | +70 | +132 | +70 |
| Three shared stages | Handwriting | −38 | −36.5 | −1.5 | +23 |
| | Brush | −1 | −47.5 | +46.5 | +33 |
| | Historical | +152 | +62 | +90 | +132 |

For example, keeping the shared starting table, the new encoder
recognized 1,497 handwriting images, a loss of 48. Against the
final table its change was from 1,532 to 1,507, a loss of 25.
The mean is −36.5. The 23-count interaction is the difference
between the two changes. For the original **dense** Faces to final
three-stage comparison, the same accounting gives −43 for the
camera and +5 for the table.

The allocation depends on the endpoints. Rotation or rescaling of
the learned coordinates can make a crossed system incompatible.
The [design](plan.md) therefore permits no choice of a crossed model
for deployment. We also replaced the last layer's running statistics
with their starting values and preserved all those results separately.
The [calculation](../../../../../research/separate_stream_writing_weights.py)
used one CPU for 1,291 seconds. [Earlier outcomes and source terms](../README.md)
still apply.
