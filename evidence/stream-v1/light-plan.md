# Recovering faint strokes under uneven light

In a [simulation on development images](script/README.md), the number of modern strings read exactly fell from 1,537 to 872. No degraded modern image was admitted as a historical sign. Test whether part of that error comes from treating a shadow as foreground.

Estimate a low-frequency plane of illumination using low quantiles of local ink. Correct the field only when the measurements agree on a substantial slope. The whole image enters the model as before. Allow no character identities, orientation labels, target boxes or manual exposure controls. Use no new learned parameters. Retain the existing trained print, historical and orientation networks. Keep the uncorrected model as a paired control.

Check every original and perturbed image in the 3,554-source stress set with the same addressed perturbations. Also inventory all clean development inputs, including lines and pages, on which the layer changes any pixel. Recompute every altered reading. Retain this change only if it adds at least 5 percentage points on the 1,595 degraded modern controls, loses at most half a point on degraded historical drawings and on either original group, and preserves the ordinary-line and page reference totals. Use a one-core CPU limit, 4 GiB RAM and no swap for up to 45 minutes per diagnostic. Keep the separate test images closed.
