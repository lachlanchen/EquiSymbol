# Whole pages, sources and controls

The first learned layout stem recovered 36 of 48 complete three-line development pages. Its newly fitted line reader raises this to 42. Mixed-language development strings sometimes receive an extra line break. Photographs, vertical script, multiple columns and complete dictionary pages remain open.

Use the continued reader for development. On the fixed combined reprint set, non-whitespace character edit rate fell from 0.0054 to 0.0031. Digit errors remained zero and the digital dictionary rate fell from 0.0070 to 0.0037. This satisfies the [prior selection rule](typography-plan.md). Both terminal states are retained locally.

### Uncut page check

For every region from an original book in the [line panel](optical-panel.json), return to the complete physical page. Preserve the same split, including the quarantine. Render the entire page at 1,600 pixels wide for the three English editions, 1,100 pixels wide for the five scanned Chinese books. Keep every page, in ascending number within each edition. Send only pixels through the automatic interface. No boxes, titles or labels enter the reader.

For each original target, restrict scoring to predicted lines overlapping its vertical midpoint band and horizontal extent. Test its whitespace-free, case-sensitive string in those lines. For a heading require a complete ASCII word in that area, permitting other material in the cell. Also report text found anywhere on the page. These are regional recall measures. They do not count every line in a volume or establish whole-page transcription. Digital lines, edited headings and agreement with previous machine readings are different endpoints. Exchange each page for the next page of its book and retain the original target and relative area.

### Additional page layouts

Take the reserved reprint strings in source order from each split. Assemble 12 two-column English pages, 12 two-column Chinese pages and 12 traditional vertical Chinese pages in each split, with four lines each. The same material supplies matched horizontal, rotated, skewed, inverted and resampled inputs. Report exact strings and Unicode edit distance before and after whitespace removal. Compare the original and upgraded automatic front ends on development. Use no manual entry of column count, direction or line boxes.

### Decision

Keep each automatic change that lowers combined reprint edit rate or improves the additional page layouts without losing more than 0.005 absolute whitespace-free edit rate on the original combined development reprints. Also require no more than two lost complete headwords or digital lines per book relative to the continued stem on development. Use development for all tuning. Run the final evaluation once after weights, geometry and scoring are fixed. Explicitly report missing printed glyphs, errors and unsupported layouts. Partial book access, generated historical drawings, human labels and legacy OCR agreement remain separate.
