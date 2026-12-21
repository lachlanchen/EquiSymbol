# When six readings agree and still get a photograph wrong

[Protocol](protocol.md) · [Result](result.json) · [Independent count](recount.json) · [Proof](theory.md) · [Public reader](../shared-reader/)

We asked the same question in print and in type. Each time we used three versions of one 8B backbone. These versions share a great deal of experience. All six agreed on 884 questions, including **48 answers with no credit**. Their agreement alone cannot establish correctness.

## Which answers would we show?

The comparison reuses all [5,000 TextVQA questions](../ink-prediction/) on 3,166 photographs. All six readings had to be available for analysis, including any response cut short. A vote required a complete nonempty reply. The words and their displayed marks had to match exactly, including spaces, punctuation and capitals. The rule called Both views requires the same answer from at least two versions in **each** presentation. Ink, Original and Answer shared one page and one question. A version could change its answer across presentations.

Of 1,274 answers issued under this rule, 1,056 earned full credit, 120 partial credit and 98 none. The 95% limits on the fraction with no credit are 6.21–9.25%. All six agreed on 48 of those 98 failures. The rule missed the target of answering at least half the questions with an upper limit below 5% on the fraction with no credit.

Rule | Issued | Mean credit issued | No credit issued | Credit overall | Value
---|---:|---:|---:|---:|---:
Ink in print | 4998 | 77.55 | 16.95 | 77.52 | -0.1223
Original in type | 4995 | 83.48 | 11.55 | 83.40 | 0.1740
Print majority | 4939 | 78.01 | 16.54 | 77.06 | -0.0981
Typed majority | 4980 | 82.66 | 12.27 | 82.33 | 0.1325
Four anywhere | 1384 | 87.96 | 8.38 | 24.35 | 0.1102
Both views with Shuffle | 1270 | 89.42 | 7.64 | 22.71 | 0.1196
All six | 884 | 93.08 | 5.43 | 16.46 | 0.1156
Both views | 1274 | 89.18 | 7.69 | 22.72 | 0.1169

Credit and zero rates are percentages. The overall mean gives zero to questions left for review. Value gives a correct answer one point, an incorrect one minus four, a proportional amount for partial credit and zero for a referral. Original in type led Both views by 0.057 points per question (paired 95% limits 0.012 to 0.100). At equal costs its advantage grows to 0.469.

Four anywhere requires four votes distributed in any way. Both views withheld another 110 replies, including 66 with full credit and 18 with no credit. The gain at the fourfold penalty was 0.0067 per request (95% limits −0.0011 to 0.0151). Replacing Ink with Shuffle gave no clear evidence of a benefit of the real stroke groups. Intervals use 10,000 paired resamples of whole photographs.

## Use the readings for inspection

The [optional comparison](../../../equisymbol/check_answer.py) can show every reply.

```sh
python -m equisymbol.check_answer --page notice.png --text 'What is the closing time?' --out six --full
```

On the archived readings, stopping as soon as the outcome was known reduced the number of calls from 30,000 to 21,410 and the number of output actions from 121,468 to 87,837. This measures saved calls on identical replies. The accepted answers remained identical. Questions answered with a fresh process may have different outputs or take different amounts of time.
