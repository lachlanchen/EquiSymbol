# The drawings can be correct while the comparison is wrong

[Design](protocol.md) · [Emissions](write.json) · [Pixel check](sealed.json) · [Masked displays](mask.json) · [Review](review.json) · [Scores](result.json) · [Recount](recount.json)

First the compact optical selector returns the requested originals. Its output can be inspected, reversed or passed back as a glyph stream. Qwen3-VL-8B then sees only the emitted drawings and a photographed question about their visible differences. It has no page, title or period names. The follow-up asks which drawing contains more dark ink and for a sentence describing a visible difference.

## Selection

On 64 familiar pages in two editions, both short requests located their originals on 61 pages (30/32 and 31/32). Asking for an explanation in the first turn reduced this to 42. Two earlier combined writers gave 9 and 12. Those writers have a different interface. Splitting the request improved selection against both. It required a second call for the comparison. Two page openings failed and stayed in the denominator.

## Dependence on the drawings

Forty requests per language actually presented two different drawings with unequal amounts of dark ink. Exactly the same drawings were shown in reverse. The table scores the initial direction against each presentation.

| Question language | Original order | Reversed | Right in both | Wrong in both |
|---|---:|---:|---:|---:|
| Chinese | 29/40 | 29/40 | 21/40 | 3/40 |
| English | 22/40 | 20/40 | 2/40 | 0/40 |

Against the original key the drop after reversal was 45 percentage points in Chinese (paired 95% interval 25 to 62.5) and 5 in English (0 to 12.5). Only the Chinese condition passed. The contrast checks whether the answer follows the image. Ink totals use original cells composited over white before resizing, with grey values below 128 counted as dark. The two language requests can specify different orders. This result does not establish a language effect in isolation.

Of all 128 requests, 53 had the right initial order of originals and the right initial response to them, including questions requiring a negative answer. On the subset of 84 requesting distinct pictures, 51 did. One project-familiar model reviewer saw 60 distinct anonymous cards covering 64 responses in a fixed 16-page subset. To count as a complete answer, the explanation had to be specific, visibly supported and consistent with the comparison. With the drawing and direction checks imposed, 8/32 passed in each orientation and just 3/32 passed both. This small single reading supplies no independent human validation.

The camera used 9.14 seconds, short and long selection 1.00 and 2.05 seconds. The second pass used 101.02 seconds in the original order and 72.08 with reversal and permitted reuse. The independent recount checked 256 selections and 248 responses. At scoring the binding checker expected a module named for its result. The same scorer was moved to that name. The preserved initial grade file and the released grade digest agree byte for byte. No response or vote changed. Original book pages, packets and free replies are private.
