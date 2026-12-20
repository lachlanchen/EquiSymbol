# Does the trained model still help when both readers are asked to be brief?

[Training and release](../follow-ink/) · [Question and controls](protocol.md) · [101 additional articles](../visual-quote/sources.json) · [Measurements](result.json) · [Verification](verification.json)

On **172 English questions shown as pictures**, the [trained page reader](../../../models/glyph-stream/follow-ink/) wrote the exact answer 106 times. The original model did so 31 times under the same instruction to copy a short passage. It frequently included the correct words within a longer answer. The advantage is largest when a complete answer must also be concise.

### Two questions on the same page

Each of 86 additional [MLQA](https://github.com/facebookresearch/MLQA) articles supplied one printed passage and two separately printed questions. We also asked the same questions with an unrelated passage. An article passed if both original answers matched and neither answer matched on the substituted page. The original and trained readers used the same Qwen3-VL-2B-Instruct weights, image processor, visible output channel and 64-decision limit. Write adds the [page update](../../../models/glyph-stream/follow-ink/) learned from SQuAD and CMRC training examples.

| Reader and instruction | Exact /172 | Contains answer /172 | Stopped /172 | Mean F1 | Both exact /86 | Exact after substitution /172 | Strict /86 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 82 | 101 | .102 | 0 | 0 | 0 |
| Write | 104 | 126 | 172 | .787 | 33 | 4 | 31 |
| Original, ask for a short span | 31 | 142 | 162 | .557 | 7 | 1 | 7 |
| Write, ask for a short span | 106 | 133 | 172 | .813 | 35 | 3 | **33** |

The added English instruction read “Copy the shortest continuous fragment of the page that answers the question. Return only that fragment.” No reference words, page coordinates or OCR results were supplied. We counted stopped replies after NFKC normalisation and stripping outside spaces. Literal counts were identical on the original English pages. Containment includes exact hits and requires the normalised answer as a substring in a finished reply. F1 compares multisets of alphanumeric runs and individual Han characters, with zero for an invalid reply.

With that instruction the 26 strict gains and no losses give a difference of **30.23 percentage points** (paired 95% article interval 20.93 to 39.53). Standard Write also exceeded explicitly instructed Original by 27.91 points (18.60 to 37.21). Adding the sentence to Write gained five articles and lost three, a difference of 2.33 points (−3.49 to 9.30). We retain the ordinary prompt.

### Words, pages and limits

On the same 86 pages, the [independent region predictor](../visual-quote/) returned both required regions on 39 articles. Standard Write passed on 31. They succeeded together on **21**. Another 18 had the two regions alone, 10 the correct written pair alone and 37 neither. The [projection and the answer](verification.json) share a visual backbone but one does not cause the other.

Fewer words can increase exact scores without improving understanding. Even with the short instruction the original produced **111** completed replies that contained the answer with additional material, against 27 for Write. A longer answer may be helpful or wrong. The score also compares only one addressed reference. These results support concise extraction on rendered English passages. Neither method passed an entire article on the six further Spanish or nine further German articles. There were no further eligible Chinese pairs. Pretraining overlap with these articles is unknown.

[All four conditions](emit.json) and [all visual selections](../visual-quote/closure.json) were closed before access to the new reference answers. Of 1,616 responses across languages and substitutions, 1,258 stopped and 358 reached the limit. They consumed 39,150 decisions. The single GPU process took 576.96 s on an RTX 4090 D, with about 114.83 kJ over the monitored board interval and peak allocation of 4.48 GB. The [separate recount](../../../research/asked_to_copy/recount.py) checked all 202 original questions in the publisher's archive, the individual [scores](rows.jsonl.gz), 18 paired writing intervals and 54 region intervals. The public ledgers retain addresses and measurements. Individual answer streams and source wording remain local.
