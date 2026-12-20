# From a sentence to a stream of glyphs and back

[Install and run](../) · [Frozen outputs](../result.json) · [Application code](../../../../equisymbol/reading.py)

Type “Translate into Chinese: The last train leaves at seven.” The reader wrote **最后一班火车七点发车。** We used the complete answer as the next page and asked “What time is mentioned on the page? Answer in English.” It wrote **7:00**. The second input has the exact bytes returned in the first turn.

[![The second request uses the marks from the first reply](again.png)](again.png)

Try [the original question as glyphs](translation.eqg), [the token file](tokens.json), [the saved train page](travel.json) or [two photographs inside a sentence](two-notes.eqg). These are inputs to the ordinary reader. Each file contains the user's request or page, with no stored model answer.

## All thirteen browser turns

Each display link shows a full browser screenshot. Open the PNG to inspect only the answer. The decision packet retains marks before pieces of a character are joined for display.

| Turn | Screen | Answer | Glyph streams |
|---|---|---|---|
| Typed English | [Display](typed.png) | [PNG](typed-answer.png) | [Answer](typed-answer.eqg) · [Decisions](typed-decisions.eqg) |
| Same question as EQG | [Display](glyph.png) | [PNG](glyph-answer.png) | [Answer](glyph-answer.eqg) · [Decisions](glyph-decisions.eqg) |
| Same question as tokens | [Display](tokens.png) | [PNG](tokens-answer.png) | [Answer](tokens-answer.eqg) · [Decisions](tokens-decisions.eqg) |
| First reply as a page | [Display](again.png) | [PNG](again-answer.png) | [Answer](again-answer.eqg) · [Decisions](again-decisions.eqg) |
| Chinese to English | [Display](chinese.png) | [PNG](chinese-answer.png) | [Answer](chinese-answer.eqg) · [Decisions](chinese-decisions.eqg) |
| Train note A | [Display](travel-a.png) | [PNG](travel-a-answer.png) | [Answer](travel-a-answer.eqg) · [Decisions](travel-a-decisions.eqg) |
| Train note B | [Display](travel-b.png) | [PNG](travel-b-answer.png) | [Answer](travel-b-answer.eqg) · [Decisions](travel-b-decisions.eqg) |
| Saved A reopened | [Display](restored.png) | [PNG](restored-answer.png) | [Answer](restored-answer.eqg) · [Decisions](restored-decisions.eqg) |
| A, morning question in print | [Display](photo-0-0.png) | [PNG](photo-0-0-answer.png) | [Answer](photo-0-0-answer.eqg) · [Decisions](photo-0-0-decisions.eqg) |
| A, evening question in print | [Display](photo-0-1.png) | [PNG](photo-0-1-answer.png) | [Answer](photo-0-1-answer.eqg) · [Decisions](photo-0-1-decisions.eqg) |
| B, morning question in print | [Display](photo-1-0.png) | [PNG](photo-1-0-answer.png) | [Answer](photo-1-0-answer.eqg) · [Decisions](photo-1-0-decisions.eqg) |
| B, evening question in print | [Display](photo-1-1.png) | [PNG](photo-1-1-answer.png) | [Answer](photo-1-1-answer.eqg) · [Decisions](photo-1-1-decisions.eqg) |
| Two notes within a question | [Display](inline.png) | [PNG](inline-answer.png) | [Answer](inline-answer.eqg) · [Decisions](inline-decisions.eqg) |

The first three inputs gave byte-identical answer streams. On the train notes, changing only the page changed the short answer from 武汉 (Wuhan) to 苏州 (Suzhou). Reloading the first page gave 武汉 again. With two pictures in one English question, the public model explained the two notes and placed Wuhan first. The [separately trained readers](../../linked-pages/examples/) reversed the cities on the same input.

These examples were written to exercise the interface. They are neither an independent language benchmark nor a measure of translation quality. The public model was Qwen3-VL-2B-Instruct without a language update, running with EquiSymbol's glyph output and the published optical weights.
