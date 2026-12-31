# Reading a report from its printed page

With two pictures the model gave a correct answer in the right place **9 times out of 26**. It did so twice in one of the 13 reports. It missed the requirement of 13 correct and located answers.

We took page 2 of thirteen [2025 Atlantic tropical cyclone reports from the US National Hurricane Center](https://www.nhc.noaa.gov/data/tcr/index.php?basin=atl&season=2025). The [documents](documents.json) include pages with unusual layouts. We wrote two [questions](questions.json) per report after reading the documents, before generation. The visual input was a full 144 dpi page and a separate picture of the question. Every request started without a previous answer. The visual path received the page pixels. The reference locations and the typed control use the document’s text layer.

## What counts as a complete answer

A complete answer must match the expected words and point to them on the right page. Each selected mark can account for at most one reference mark. We require at least 80% precision and 80% recall on this one-to-one spatial matching. A correct quotation of the same words at the wrong location can therefore miss. Only the two views of the correct printed page have matching image coordinates. The other rows show exact words only.

| Input | Exact /26 | Located /26 | Both /26 | Both questions /13 | Input errors | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed page and question | 8 | — | — | — | 0 | 25.53 |
| Printed page, typed question | 9 | 19 | 9 | 1 | 0 | 64.52 |
| Printed page and question | 9 | 19 | 9 | 1 | 0 | 64.61 |
| Another report with the same pictured question | 0 | — | — | — | 0 | 64.40 |

A [retrospective check](address-limit.md) asked which quotations the pictured streams could have supported. We examined all runs of up to 96 marks on the proposed reading of each page. The reference boxes could be matched on all 26 questions. For **25**, a run also spelled the reference answer. The model chose a different response on 16 of those 25 cases. On 15 of these 16 errors the pictured question itself had the correct spelling. The remaining miss among the 26 had no exact spelling in a run at the required location. See the [counts](address-limit.json) and [implementation](../../../research/visual_desk/nhc_reach.py). This limit uses the answer key and cannot serve as a decoder.

With the question image fixed, changing from a displaced page to the matching page changed exact answer accuracy by 34.6 percentage points (95% interval 19.2 to 50.0). We resampled reports, keeping the two questions together. The application made 104 requests on a single CPU core. Total time was 225.4 seconds including a model restore of 4.56 seconds. Per-condition times sum individual requests.

## Open the original answers

The [first complete answer and first miss](report-cases/examples.json) follow the original document and question order. The desktop test opened the source PDF and selected its second page. The phone layout received the matching page image. Each replay verified the displayed request, saved record and downloaded output against the offline run. Source links point to the report, and the two percentages refer to location.

| Selection | Question | Model answer | Reference | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First complete answer | [What was the estimated minimum central pressure?](report-cases/success-question.png) | [1014 mb](report-cases/success-answer.png) · [EQG](report-cases/success-answer.eqg) | [1014 mb](https://www.nhc.noaa.gov/data/tcr/AL012025_Andrea.pdf#page=2) | 100.0 | 100.0 |
| First miss | [What did the low pressure area develop along?](report-cases/failure-question.png) | [decaying stationary front](report-cases/failure-answer.png) · [EQG](report-cases/failure-answer.eqg) | [a decaying stationary front](https://www.nhc.noaa.gov/data/tcr/AL012025_Andrea.pdf#page=2) | 100.0 | 95.8 |

The authors chose these questions after reading the reports. The sample covers one page from each report, with two questions sharing a page. It measures a specific reader on these documents. A different season, a new report layout or independently written questions could change the result. Verify the selected words and their context before using a response.

See the [original plan](reports.md), [application run](applications.json), [scores](reports-result.json), [browser test](../../../research/visual_desk/nhc_browser.py) and [local reading instructions](../../../docs/glyphs.md). The full pages stay with the publisher.
