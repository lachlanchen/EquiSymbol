# Reading a page without the word table

[Design](protocol.md) · [Mathematics](geometry.md) · [Training](training.md) · [Model inventories](release.json) · [Decision](decision.json)

A reader with no word lookup could still use what it saw. With the question and the page visible, Predict located 123 of 512 answers in sans type. Removing the question left 24 correct locations. Removing all visual evidence before contextual processing left three. Yet the same weights with word grouping and lookup recovered **244** locations. The difference cost 121 correct answers for a saving of 5.44 MB.

## What the model must do

Given a question and a printed article, the reader returns a continuous interval of marks. We count the annotated location, the spelling of an accepted answer and whether it located **both** answers to different questions about the same article. An accepted string can occur at a different position. The [comparison articles](../evidence-geometry/documents.md) have been tested before. We use the same 128 English comments and 128 Chinese stories for the main comparison. Individual scores count 512 questions per print and pairs count 256 articles.

| Reader | Sans location | Spelling | Pairs | Serif location | Spelling | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Bound | 244 | 229 | 72 | 242 | 241 | 68 |
| Answer words | 246 | 231 | 74 | 238 | 237 | 60 |
| Predict words | 244 | 228 | 71 | 230 | 229 | 58 |
| Moved words | 248 | 232 | 74 | 233 | 232 | 61 |
| Answer grid | 122 | 111 | 24 | 120 | 119 | 24 |
| Predict grid | 123 | 112 | 26 | 122 | 121 | 24 |
| Moved grid | 123 | 113 | 24 | 122 | 121 | 26 |

Bound is the six-block reader in use. The next three rows give the word path for each new model. The last three give the same models grouping successive triples separately in the question and article. The grid path retains the character alphabet, geometry and visual agreement between fields. It removes both lexical boundaries and the dictionary. Their individual contributions cannot be distinguished here.

## Does predicting missing visual states help?

Answer learned the annotated answer and the instructor’s distribution. Predict additionally predicted the instructor’s centered hidden states at masked positions, using the original page coordinates to align different groupings. Moved used the same targets shifted halfway along each passage. Across 32,388 updates per model, the three courses hid the same 42,484,543 mark positions including repetitions.

In sans and serif type, Predict gained 0.20 and 0.39 percentage points over Answer on the grid. Paired 95% intervals were [−2.15, 2.54] and [−2.15, 2.93]. Against Moved the estimates were zero in both prints with intervals [−2.15, 2.15]. The experiment gives no evidence for a benefit specific to the correctly aligned targets. The intervals resample whole articles within collections 10,000 times, sharing draws across contrasts. They describe variation among articles at fixed weights.

| Grid | Print | Location gain over erased question | Over missing vision | Location vs Bound | Spelling vs Bound | Pairs vs Bound |
|---|---|---:|---:|---:|---:|---:|
| Answer | sans | 18.8 [15.2, 22.3] | 23.2 [19.5, 27.0] | −23.8 [−28.3, −19.3] | −23.0 [−27.5, −18.6] | −18.8 [−24.2, −13.3] |
| Predict | sans | 19.3 [15.6, 23.0] | 23.4 [19.5, 27.3] | −23.6 [−28.1, −19.3] | −22.9 [−27.3, −18.6] | −18.0 [−23.4, −12.9] |
| Moved | sans | 18.2 [14.6, 21.7] | 23.2 [19.5, 27.0] | −23.6 [−28.1, −19.1] | −22.7 [−27.0, −18.4] | −18.8 [−24.2, −13.7] |
| Answer | serif | 17.8 [14.1, 21.5] | 23.0 [19.3, 26.8] | −23.8 [−27.9, −19.5] | −23.8 [−27.9, −19.5] | −17.2 [−22.3, −12.1] |
| Predict | serif | 19.9 [16.2, 23.6] | 23.4 [19.7, 27.1] | −23.4 [−27.7, −19.1] | −23.4 [−27.7, −19.1] | −17.2 [−22.3, −12.1] |
| Moved | serif | 18.2 [14.5, 22.1] | 23.2 [19.5, 27.0] | −23.4 [−27.7, −19.1] | −23.4 [−27.7, −19.1] | −16.4 [−21.5, −11.7] |

All columns are differences in percentage points with paired 95% intervals. When vision is removed, length and position remain visible and the pen can still return the selected pixels. All three grid models respond to the question and to the page. None retains enough of Bound’s accuracy. Even with word grouping, Answer lost nine English spellings out of 256 in serif type. Its lower limit for the pair difference was −6.64 points against the required −5. Predict also failed in serif type. **Bound remains the default.**

## Complete cost

Predict with word grouping uses 17,633,948 floating entries and 3,145,728 discrete assignments. Its grid export uses 17,533,724 floating entries and zero such assignments. The packages including alphabet and fonts occupy 107,638,552 and 102,202,210 bytes respectively. These counts include the camera and pen. The [runtime record](fresh-freeze.json) reports separate auxiliary memory and peak allocations.

Each warm pass timed both questions for the first 16 qualifying articles per main collection, a total of 64 serial requests. We show the median of three passes, the median of 192 calls including the spelling step, and the number of identical repeat records out of 192. Restore time is separate. All rows ran on one RTX 4090 D. Each call starts with the encoded page and ends with the returned answer.

| Input | Restore s | Sans pass s | Median ms | Identical | Serif pass s | Median ms | Identical |
|---|---:|---:|---:|---:|---:|---:|---:|
| answer grid | 1.89 | 0.2268 | 3.52 | 192 | 0.2403 | 3.81 | 192 |
| answer lexical | 2.26 | 0.2530 | 3.90 | 192 | 0.2587 | 4.03 | 192 |
| predict grid | 1.49 | 0.2268 | 3.53 | 192 | 0.2351 | 3.66 | 192 |
| predict lexical | 2.09 | 0.2863 | 4.21 | 192 | 0.2547 | 4.03 | 192 |
| moved grid | 1.41 | 0.2586 | 4.10 | 192 | 0.2486 | 3.89 | 192 |
| moved lexical | 2.30 | 0.2587 | 4.06 | 192 | 0.2802 | 4.34 | 192 |
| answer blind | 1.41 | 0.2349 | 3.79 | 192 | 0.2461 | 4.00 | 192 |
| predict blind | 1.38 | 0.2545 | 3.95 | 192 | 0.2459 | 3.89 | 192 |
| moved blind | 1.40 | 0.2398 | 3.77 | 189 | 0.2468 | 3.86 | 192 |

Blind uses the grid with visual evidence removed. Three of its repeated Moved records differed in sans type. The [prior Bound measurements](../evidence-geometry/) gave 3.62 and 3.26 ms per typical call. Grid prediction took 3.53 and 3.66 ms. This change cannot support a speed claim at comparable accuracy.

## Results by collection

Each row counts two questions per article for locations and spellings and one pair per article. The two smaller comparison collections and all four development collections are descriptive. All requests were retained. The [development](development-freeze.json) and [comparison](fresh-freeze.json) output archives were closed before scoring. The two GPU stages took 158.5 and 207.1 seconds with no swap. Original page images and individual answer traces remain private.

### [Comparison articles](fresh.json)

| Collection · articles | Reader | Sans location | Spelling | Pairs | Serif location | Spelling | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| en-reddit · 128 | Bound | 162 | 148 | 55 | 162 | 161 | 52 |
| en-reddit · 128 | Answer words | 162 | 148 | 57 | 153 | 152 | 44 |
| en-reddit · 128 | Predict words | 163 | 148 | 56 | 150 | 149 | 43 |
| en-reddit · 128 | Moved words | 165 | 150 | 57 | 151 | 150 | 44 |
| en-reddit · 128 | Answer grid | 97 | 86 | 22 | 94 | 93 | 22 |
| en-reddit · 128 | Predict grid | 99 | 88 | 24 | 97 | 96 | 22 |
| en-reddit · 128 | Moved grid | 101 | 91 | 23 | 100 | 99 | 25 |
| en-wiki · 37 | Bound | 51 | 47 | 19 | 54 | 53 | 20 |
| en-wiki · 37 | Answer words | 53 | 47 | 21 | 56 | 55 | 22 |
| en-wiki · 37 | Predict words | 54 | 48 | 22 | 57 | 56 | 23 |
| en-wiki · 37 | Moved words | 52 | 46 | 20 | 55 | 54 | 21 |
| en-wiki · 37 | Answer grid | 36 | 34 | 10 | 42 | 41 | 12 |
| en-wiki · 37 | Predict grid | 38 | 36 | 12 | 44 | 43 | 13 |
| en-wiki · 37 | Moved grid | 39 | 36 | 11 | 45 | 44 | 13 |
| zh-writing · 128 | Bound | 82 | 81 | 17 | 80 | 80 | 16 |
| zh-writing · 128 | Answer words | 84 | 83 | 17 | 85 | 85 | 16 |
| zh-writing · 128 | Predict words | 81 | 80 | 15 | 80 | 80 | 15 |
| zh-writing · 128 | Moved words | 83 | 82 | 17 | 82 | 82 | 17 |
| zh-writing · 128 | Answer grid | 25 | 25 | 2 | 26 | 26 | 2 |
| zh-writing · 128 | Predict grid | 24 | 24 | 2 | 25 | 25 | 2 |
| zh-writing · 128 | Moved grid | 22 | 22 | 1 | 22 | 22 | 1 |
| de-writing · 64 | Bound | 11 | 8 | 1 | 12 | 12 | 0 |
| de-writing · 64 | Answer words | 10 | 9 | 0 | 10 | 10 | 0 |
| de-writing · 64 | Predict words | 11 | 10 | 0 | 11 | 11 | 0 |
| de-writing · 64 | Moved words | 11 | 10 | 0 | 12 | 12 | 0 |
| de-writing · 64 | Answer grid | 2 | 2 | 0 | 4 | 4 | 0 |
| de-writing · 64 | Predict grid | 6 | 6 | 0 | 4 | 4 | 0 |
| de-writing · 64 | Moved grid | 2 | 1 | 0 | 3 | 3 | 0 |

### [Development articles](development.json)

| Collection · articles | Reader | Sans location | Spelling | Pairs | Serif location | Spelling | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| en-news · 192 | Bound | 274 | 254 | 100 | 275 | 273 | 100 |
| en-news · 192 | Answer words | 284 | 263 | 105 | 280 | 278 | 109 |
| en-news · 192 | Predict words | 283 | 264 | 105 | 281 | 279 | 112 |
| en-news · 192 | Moved words | 284 | 264 | 105 | 279 | 277 | 109 |
| en-news · 192 | Answer grid | 206 | 195 | 61 | 216 | 213 | 69 |
| en-news · 192 | Predict grid | 198 | 184 | 51 | 210 | 207 | 62 |
| en-news · 192 | Moved grid | 204 | 191 | 59 | 215 | 213 | 68 |
| en-reviews · 149 | Bound | 158 | 148 | 48 | 159 | 158 | 46 |
| en-reviews · 149 | Answer words | 157 | 147 | 50 | 168 | 167 | 55 |
| en-reviews · 149 | Predict words | 156 | 147 | 48 | 170 | 169 | 55 |
| en-reviews · 149 | Moved words | 156 | 147 | 49 | 167 | 166 | 52 |
| en-reviews · 149 | Answer grid | 112 | 98 | 26 | 98 | 97 | 20 |
| en-reviews · 149 | Predict grid | 115 | 102 | 26 | 103 | 102 | 24 |
| en-reviews · 149 | Moved grid | 115 | 103 | 26 | 100 | 99 | 21 |
| zh-news · 24 | Bound | 19 | 18 | 4 | 16 | 14 | 3 |
| zh-news · 24 | Answer words | 19 | 18 | 5 | 14 | 13 | 1 |
| zh-news · 24 | Predict words | 19 | 18 | 5 | 14 | 13 | 1 |
| zh-news · 24 | Moved words | 16 | 15 | 3 | 14 | 13 | 1 |
| zh-news · 24 | Answer grid | 4 | 4 | 0 | 5 | 5 | 0 |
| zh-news · 24 | Predict grid | 5 | 5 | 0 | 5 | 5 | 0 |
| zh-news · 24 | Moved grid | 4 | 4 | 0 | 2 | 2 | 0 |
| zh-reviews · 20 | Bound | 6 | 6 | 0 | 6 | 5 | 0 |
| zh-reviews · 20 | Answer words | 4 | 4 | 0 | 4 | 3 | 0 |
| zh-reviews · 20 | Predict words | 4 | 4 | 0 | 4 | 3 | 0 |
| zh-reviews · 20 | Moved words | 4 | 4 | 0 | 4 | 3 | 0 |
| zh-reviews · 20 | Answer grid | 3 | 3 | 0 | 3 | 3 | 0 |
| zh-reviews · 20 | Predict grid | 3 | 3 | 0 | 3 | 3 | 0 |
| zh-reviews · 20 | Moved grid | 3 | 3 | 0 | 3 | 3 | 0 |
