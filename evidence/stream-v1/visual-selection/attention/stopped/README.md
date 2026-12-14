# Should the model finish reading a quotation before selecting it?

[Use the complete reading on a local desk](http://127.0.0.1:8180/read?pointer=complete) · [Study design](design.md) · [Search guarantee](method.md) · [Results](result.json) · [Independent replay](verification.json)

A visual reader proposes locations on the source page. A language model estimates how likely the proposed spelling is as an answer, including the probability of stopping. We tested whether that evidence would rescue a lower-ranked location. The chosen answer consists of the original glyph images. A transcription error cannot change the ink at a selected position.

For each candidate interval we added $\log(1+31G)$ to its visual score, where $G$ is the probability of the estimated answer and its stop. The maximum bonus is five bits. The [formal result](../../../../../research/formal/StreamStoppedChoice.lean) bounds the set of possible winners before any answer scoring. Equal spellings keep their visual ordering.

## Where the complete answer helped

We reused 513 articles, each with two questions. Each entry gives exact locations followed by articles with both locations correct. The mixed view includes drawings without a supplied character code.

| Attention supplied by | Additional evidence | English / 376 | Both / 188 | Chinese / 650 | Both / 325 |
|---|---|---:|---:|---:|---:|
| Native | None | 196 | 48 | 146 | 24 |
| Native | First token | 199 | 51 | 151 | 26 |
| Native | Through the stop | 199 | 50 | 157 | 28 |
| Qwen | None | 243 | 79 | 150 | 21 |
| Qwen | First token | 218 | 65 | 158 | 22 |
| Qwen | Through the stop | 234 | 75 | 167 | 24 |

The native model gained four Chinese articles over its original selector (95% paired interval +0.31 to +2.46 percentage points). The interval against first-token scoring included zero. The English gain of two articles over the original selector also had an interval containing zero. With Qwen the complete reading lost four English articles and gained three Chinese articles against the original selector. Neither model cleared all the superiority requirements.

The native variant passed the separate criterion for an optional interface. On [48 one-core replays](processor.json) the estimated inputs matched in every case and 45 locations matched the GPU choices. Median warm time was 2.68 seconds per English request and 4.82 seconds per Chinese request. Replacing a glyph within the chosen answer and reading again kept 31 intervals unchanged. The answer still contained the replacement on 35 trials. The other trials illustrate a limit of preservation. The page keeps the original marks, but the model may select a different section after a single edit.

The [browser replay](browser.json) covers typed requests, binary streams, offline HTML and four edits. These are interface checks on known examples.
