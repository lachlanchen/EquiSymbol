# Which axis separates the lines?

The first column switch [misread a contents page](README.md). Vertical alignments of numbers and letters recurred across many horizontal rows. Before a page changes readers, test whether long gaps in the ink separate rows or columns. Retain every earlier optical weight, script choice, cell and source orientation. The user supplies no crop and no mode.

## Direction test

On a proposed page, downsample to at most 1,280 pixels on its longer edge. Estimate ink by comparing gray levels to a local background. Remove very long straight rules. Within overlapping square windows, compare the standard deviations of mean ink by row and by column. Limit each projection to twice its local average plus 0.05 to reduce the influence of lines. Compare aggregate row to column contrast, averaged over windows accounting for local coverage. Reject pages without enough ink. Learn no new image parameters. A large ratio favors horizontal lines and vetoes the existing decision. Run this computation only after the earlier 0.55 image test. Leave prior chart decisions alone.

Use the 24 development pages and the single failed contents page. Among maxima of 0.80, 0.95, 1.10, 1.25, 1.40, 1.55, retain the largest that rejects the error. Keep at least 18 of 24 development pages and no new false positives. Stop if no setting qualifies. Do not use readings of the 96 earlier test scans. The earlier validation is a regression check after this intervention.

## Separate images

From the same publisher index and grouping algorithm choose both hash-ranked scans in each of the 24 eligible groups *after* the original 108. Protect all text, questions and answers. Leave the existing 48 reserved book groups intact. From each of the three private English dictionaries, including the bilingual root and affix books, exclude page numbers in all earlier chart partitions. Take the first 24 remaining pages by physical number to emphasize contents, then 72 further by ascending SHA-256 of UTF-8 `axis/1/{book}/{one-based page}`. Render with the unchanged 1,100-pixel book camera. Skip only identical pixel rasters across partitions or inside this sample and count all exclusions and shortages. Require at least 64 distinct per dictionary. These are new routing inputs. The books have been used previously, including in training. Do not make an unseen-book claim.

## Outcome

Record source digests before any new held predictions. Run the actual earlier chart reader first. On each of the 48 scans and 288 controls, report original detector, directional decision and combined routing. Require at least 36 of 48 scans, zero false switches to columns in new controls, zero such false switches on the original 597 controls, intact prior chart decisions, and at least 72 of 96 older scans. Record any earlier chart false positives too. Only after a pass and the independently frozen character readings may the original paired error tests in the [deployment rule](plan.md) be run. If they fail keep the general mode and retain the intervention as a measured alternative. Use one CPU with 5 GiB and no swap for each stage, at most 90 minutes per stage. No optimization or fallback through a general language model.
