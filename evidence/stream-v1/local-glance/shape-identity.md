# When does a small picture identify a Chinese character?

The [second look](centres.json) misnamed 22,029 Han characters at isolated centres in one typeface. The [pen transform](../../../docs/reading-mathematics.md) is invertible in exact arithmetic at known strength, but shrinking it to a byte image can erase a distinction. Test two separate questions on the existing pictures, using no new model outputs.

## How much room do the pixels leave?

Rebuild the exact source bytes of the 226 passages and their two questions in each of the four types. Use the horizontal advance and a 37-pixel line, from 28 pixels above the writing baseline to 9 below, as an oracle cell for each printed Han centre. Keep the real ink at these coordinates, including overhangs. Report how many readings a single table indexed by the following pictures could recover, after seeing **all answers to this character test**. Pool within face. Do not give the table a question, location or neighbouring cell as an additional input.

* The observed cell with white borders trimmed.
* The same cell after an additional three-quarter horizontal thickening and half vertical thickening of its ink, and rounding once to the nearest byte. Include the full cell in the transform before trimming. Use the exact dyadic numerator as a control. Repeat with both signs reversed to thin the strokes. Use white outside the picture when extracting a cell. Clip each pen neighbourhood at the boundary of that cell.
* The observed cell trimmed and reduced to a 16 by 16 grid with box averaging and rounded bytes. Also test a single bit per pixel at 16 and 8 pixels per side, with a one for at least 128 ink. A white cell always stays white.

Group by exact equality including dimensions. Sum the modal multiplicities over occupied groups and subtract from the total to count forced misses. Include all face substitutions and repeated occurrences. Compare each rounded form with the exact one to distinguish source aliases from losses during conversion. A ceiling fitted to the evaluation answers measures ambiguity on these particular samples. It makes no claim of robustness to new cameras, noise or scripts.

## Can a reader find a sign without knowing its name?

Use a different input for this check. Take only the original line camera's marks, rectangles and actual page and question pixels. No gold cells, printed centres, typeface codes, gold vocabulary or correct names enter the search. Compare each question mark to all marks in the same passage by equality of its raw trimmed image, the three grid projections above, or its proposed nonempty spelling. Use a shared empty result for the absence of an ink shape or spelling. Never match two such absences. Preserve **every** tie. Grade afterwards with the published centre test. A correct link needs both marks to isolate a single printed centre and that centre to be the same Han character at both ends.

Count all original Han question occurrences. State how many also occur in the source, how many have isolated endpoints, how many have any correct link, and how many recover the occurrence without a false link. Count incorrect links even when the character has no match. Also count retrieval for a misnamed query at an isolated centre. Keep failed pictures in the total. Report the oracle cell baseline separately on the same input images. No model selection, question answering or new training. The aggregate determines whether matching without names warrants a learned visual address in future work.

Save hashes and aggregate counts only. Reuse the existing private inputs. One CPU core, at most 5 GiB RAM, no swap, 30 minutes and 32 MiB of new storage.
