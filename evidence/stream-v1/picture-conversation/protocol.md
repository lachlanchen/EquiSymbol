# Reading a passage across several questions

[Visual writer](../visual-dialogue/method.md) · [Page layers](../positioned/protocol.md) · [CoQA](https://stanfordnlp.github.io/coqa/) · [Official paper](https://arxiv.org/abs/1808.07042)

The new writer receives answer supervision on single requests. Can it also follow a conversation, where interpreting a later question can require an earlier reply? Use the public session as it stands at commit dabbb622. Preserve all direct decisions, including an incorrect first answer.

## Inputs

Take the first four questions in each of 20 development stories from each of five CoQA domains. Order eligible stories in each domain by increasing SHA-256 of the UTF-8 string "ink-conversation/1200358/" followed by the original story ID. Require a new story ID, no identical whitespace- and case-normalized passage in the original training set or the new 32,768 training requests, a separate story per page and printable words in both views. Report all exclusions. Select before any generation and without inspecting the development answers. These are previously studied development collections, not an unseen benchmark. The pretraining history of the Qwen backbone is unknown.

Print the complete English passage at the ordinary face and each English question at the second face with a deterministic change of illumination and angle. Add the same pictured instruction, "Answer briefly from the passage. Give only the answer." plus a newline before every question. Use damage index 1 plus the first four hexadecimal digits of the SHA-256 of story ID, slash, then one-based turn number, taken modulo 31. The variable input consists entirely of pixels. Crop and reconstruct each image through the same visual layer as the interactive reader. No transcription or reference is passed to the writer.

## Conditions

Use the terminal predictive update and the original backbone at the same precision, regardless of earlier scores. Hold the question and page fixed across these conditions.

1. Reopen the full page for the first question. Keep the page prefix. Ask questions two to four as fresh requests against the page, with no previous answers.
2. Reuse the exact first reply. Ask questions two to four as follow-ups, keeping the model's **own** questions and answers in the conversation. The questions still come from CoQA. A follow-up sees no answer from the independent comparison. Trace the earlier output glyph route into the history. If a malformed or capped reply prevents continuation, count every missing follow-up as a failure. Never substitute a supplied answer.
3. On the first five selected stories of each domain repeat all four independent questions with a fresh computation of the whole input. Compare the glyph stream and stop, separately from answer quality. On the first selected story per domain replay the intact conversation in the same way. A cache change can alter a numerical tie. Carry-score agreement cannot be assumed.

Use single requests with up to 64 generated decisions. The page prefix contains only the source through its closing visual delimiter. Keep time for four independent questions inclusive of opening the page, the neural updates and glyph feedback, with and without reuse. Use alternating order by selected story. No model load, file access or result export in this time. Distinguish first use, page reuse and the full four-question costs. Exclude the first story overall from the paired timing statistic to separate startup. Record actual output counts. No inference-speed claim if the outputs differ on more than 1% of matched requests or the paired story-level lower confidence limit on total time saved is nonpositive. Credit only complete identical pairs for a claim of exact reuse.

## Primary diagnostic

Close both arms and authenticate all archived answer packets before turning to the official answers. Use CoQA's original development evaluator for per-turn EM and F1. Score unavailable, malformed, blank and capped answers as zero. The primary quantity is mean F1 across questions two to four, averaged first within story and then over the stories. Compare the predictive model's conversation against its independent answers and separately against the untouched model's conversation. Require both paired lower 95% percentile limits above zero for evidence of an advantage. Use PCG64(1200358) and 10,000 draws of whole stories. Report the first question, each later position, domains, all-four exact and both writers' losses. The outcome tests these printed conversations only. Retain the controls on failure. No promotion or checkpoint selection on CoQA.

One core, no swap. Allow 8 GiB and one hour each for forming images and scoring. Use one RTX 4090 D, 20 GiB host, at most 19 GiB peak GPU allocation and two hours per writer. Keep source wording, pages, releases of private model state, generated words and response archives local. Publish aggregate measurements and hashes.
