# Matching two answers to two questions on the same passage

On 64 previously evaluated articles, the grounded checkpoint assigned two supplied answers to their questions correctly on 57 articles. When generating without supplied answers, it answered both questions exactly on eight articles. The balanced parent scored 49 and two on the same measures. Each article contributed one passage and two questions. [Results](result.json)

| Language and checkpoint | Correct / tied / reversed assignments | Each question independently preferred its own answer | Exact free replies | Both free replies exact |
|---|---:|---:|---:|---:|
| English, balanced parent | 21 / 0 / 11 | 1/32 | 0/64 | 0/32 |
| English, grounded candidate | 28 / 0 / 4 | 10/32 | 19/64 | 5/32 |
| Chinese, balanced parent | 28 / 0 / 4 | 15/32 | 12/64 | 2/32 |
| Chinese, grounded candidate | 29 / 0 / 3 | 18/32 | 15/64 | 3/32 |

The assignment compares the sum of two complete log probabilities when the answers are matched to their questions with the sum when they are exchanged. Each question appears once on both sides, as does each answer, including its end marker. Any additive cost depending only on the answer, such as an invariant preference for a short wording, cancels exactly. Each checkpoint scored all four cells of every article with the original prompts and full answer histories. All 512 cells fit without truncation. The matrix uses the first stored reference for each question. The free-reply grade accepts any original reference under the original normalization and requires a natural stop. [Registration](registration.json) · [Scorer](diagnose.py)

Nine English assignments changed from reversed to correct, and two changed in the opposite direction. One Chinese assignment changed from reversed to correct. Even among the 57 articles the candidate assigned correctly, neither free reply was exact on 31 articles. On the first such English article, *Chloroplast*, the candidate favored the correct assignment of “The Min system” and “filaments” by 11.69 nats. Its free replies were “MinD” and “chloroplast”. [All matrices, token log probabilities and archived replies](matrices.jsonl.gz)

| Wrong free replies | Total | Entire reply occurs verbatim in passage | Matches companion reference, literal / normalized | Hit generation cap |
|---|---:|---:|---:|---:|
| English, balanced parent | 64 | 16 | 0 / 0 | 15 |
| English, grounded candidate | 45 | 39 | 1 / 2 | 0 |
| Chinese, balanced parent | 52 | 21 | 1 / 1 | 2 |
| Chinese, grounded candidate | 49 | 31 | 0 / 0 | 0 |

The candidate stopped on all 128 free replies. Of 94 replies graded wrong, 70 were nonempty strings found verbatim in the source passage after trimming outer whitespace. Only two matched the other question’s reference under the original normalization. These counts overlap. A substring match establishes that the wording occurs in the passage. Determining whether a different wording is semantically acceptable would require a separate judgment. The diagnosis reuses the original article cohort and its archived free outputs. [Recorded classifications](result.json)
