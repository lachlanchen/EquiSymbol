# How the input streams handle line breaks

The first score check stopped on an assertion before writing any grades. Its code at [da769ee7](https://github.com/lachlanchen/EquiSymbol/blob/da769ee7/research/service_rows/grade.py#L126) required the displayed transcription to be identical to the submitted string. The actual application maps each newline to one space and each full-width question mark to its ASCII counterpart. Comparing all 764 submitted jobs with the frozen streams found these two substitutions only. Every codepoint position remains aligned.

The scoring code now checks those exact conversions. An independent check compares every character at its original position. The site, captured images, inputs, model outputs, target ranges, accepted spellings and thresholds are unchanged. No inference was repeated. The typed comparison tests a correctly spelled page after the application's ordinary space conversion. It cannot isolate the contribution of visible row breaks in the screenshot.

The failed invocation was `957b247bc74143b597a207be6a98f8a8`. Its log digest was `ac406b7e4d33d62c2fd2f5a6d83acda427b59f18904b8e2deb971a1e474086cb`. The implementation digest was `766b225c58d7e833d29aee22c71712b230bfe4d8a4efe3cb729d527ce0ba521a`. The original [answer receipt](emit.json) has digest `5f150509983b00342b1b2f9ddc1cb43284c1a460609ee5bf0c4a7d8f3594d4c8`.


A second pass stopped at the same equality check on a cell that itself contained a line break. The source cell must still match its original range exactly. The displayed slice must match after that single kind of space substitution. The literal answer score always uses the unmodified target. Invocation `64742fec734e4989a2365c89dceb47fd`, log digest `3a897e9e7103f076bb4b5f4bbade7a2f2d1cdaac1cabf2f39a4d37d02698f9bc`, implementation digest `e479924d04d1c138f1088ab9b72a87655c34a62be00fbdf01d00063f7ae00ff6`.
