# Recover small, ruled print

The [original automatic reader](forms/training-camera.json) scored mean word F1 0.280 on the 149 diagnostic forms, compared with 0.070 after rotating page identities. The compass chose vertical writing on 68 forms and a quarter turn on 18. The first two inspected failures both have upright text and long line segments. This suggests the compass confuses ruling with vertical strokes. The previous local-patch rule for [large book pages](sheet-scale/README.md) leaves medium-resolution sheets on the whole-thumbnail path.

## Development intervention

Use medium sheets with both sides at least 320 pixels and the longer side at least 480. Keep the existing high-detail branch on larger sheets and preserve all decision paths on short lines. Use the same layout, compass and line weights. Compare the existing release with two new observations. First, sample patches from original pixels at a scale determined by connected ink sizes. Second, remove long horizontal and vertical line segments before finding the patches and passing the continuous ink field to the reader. The detector still predicts its own reading order, strips and text. Report how many sheets actually take each branch. These two development passes can change the observation of the same image only. Form values, script identity and edition metadata may never reach the reader.

Use [the same scoring rule](forms-plan.md). Keep the stronger of the two observations by mean F1 on all 149 development pages if the lower end of its paired 95% change interval exceeds zero, mean spatial recall increases, median time per page is under 2.5 seconds, and no aggregate exact count declines on the 728 lines, 156 original book pages or 180 typeset pages. An unchanged geometry branch can be verified by replaying branch eligibility and checking the previous receipts. If neither passes, keep the compact-strip camera. Report the first gain and loss by page address and word counts.

No new weights or OCR labels. One low-priority CPU core, 4 GiB RAM, no swap and at most an hour per pass. Keep all 50 external test sheets closed through development.
