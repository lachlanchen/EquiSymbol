# Ordinary screenshot size refusals

The first optical pass stopped in the unrelated-page screen when an original image exceeded the reader's declared size envelope. The code at `80bfcbd1` passed that exception out of the measurement loop. No completed optical ledger, model run or reference score was produced. The retained run log has SHA-256 `e5360bdfae1f34f464dfc49825b4f3427545bb8f6c271d62f09e1e3743f0d96c`.

For ordinary screenshots alone, report a size refusal when the unmodified camera raises its size error and the original image independently exceeds 8,192 pixels on one side or eight million pixels in area. Keep the original image, dimensions, position and hash. Report these refusals separately from in-range no-match decisions. Neither case activates the camera. Test all 320 original images and report how many reach the silhouette scan. All other failures still stop the run. Keep the model, eligibility rule, scores, thresholds and camera code unchanged.
