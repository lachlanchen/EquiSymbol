# Passage-span comparison

The three heads use frozen Qwen3-0.6B features and predict a span of up to 24 tokens. The radial and global heads each contain 132,314 trainables. The independent start/end head contains 131,266. All were trained on 4,096 SQuAD training paragraphs with identical batch order. On 256 held SQuAD questions their token F1 percentages were 18.13, 23.06 and 29.18. On 128 English TyDi questions the scores were 25.74, 36.52 and 41.02. The radial extractor missed the preregistered margin against globally normalized spans on both sets.

Restore the pinned base with the research asset utility and run a single head from the repository root.

~~~sh
python -m research.chat_assets
python -m radial.span --arm global --passage 'The harbor opened in 1981.' --question 'When did it open?'
~~~

[Training digest](fit.json) · [Original protocol](../../research/span-protocol.md) · [Generated spans and scores](../../evidence/span/) · [Backbone attribution and license](../passage-reader/README.md)
