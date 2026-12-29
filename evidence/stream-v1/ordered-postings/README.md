# Faster searches over a visual page index

A short question can match the same mark millions of times in a book. The [original visual reader](../reading-library/) concatenates and sorts the matching addresses, then searches again for the previous two. The [page merge](../../../equisymbol/document_eye/postings.cpp) reads each relevant list in order. It combines alternative readings of the same address first and carries only the columns needed for the next two marks. Page boundaries reset the computation. Both versions use the same learned weights and page arrays.

For the nine books, the first eight questions and first eight English headwords were each timed twice, in opposite method order on a single CPU thread. The median time from marks through ranking fell from **7.09 s to 0.311 s** across the 32 readings. The ratio of medians was 22.82. This fixed sample includes several costly searches. It overstates the speedup for the typical question in the larger set.

| Search including reading the query | Requests | Original median | Page merge median | Original 95th percentile | Page merge 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Questions, nine books | 72 | 114 ms | 30 ms | 40.87 s | 0.95 s |
| Entry names, nine books | 384 | 2.52 s | 111 ms | 5.70 s | 203 ms |

The two full runs read query images on a 4090 D and used one host core. Every [book score array](books.json) agreed exactly, both within the nominated volume and across the shelf, including 26 ties at the top of the 912 rankings. The search reused 97,437,332 bytes of arrays. Initial compilation took 0.62 s. The complete book check, including the repeated matched timings, took 491 s and peaked at 3.25 GiB of host memory in its process group.

In a separate [photograph comparison](photos.json), each pass ranked 512 questions over 512 photographs on one CPU thread. Over three alternating passes, median time for a full pass fell from 5.55 s to 1.04 s. Median individual latency fell from 5.00 to 1.55 ms. All 5,505,024 feature values and 2,560 rankings matched, with the same 30,211,879 visits and 30,193,504 matches. The check took 28 s including 0.72 s for compilation. Neither check used swap.

Both comparisons meet the [prior criteria](protocol.md) for enabling `ilm-books --fast`. Building the index and generating an answer are separate costs. Identical rankings preserve the [failures on English word origins](../reading-library/books.md) as well as the successes. The executable verifies the release before compiling local code. Omit `--fast` to use the original implementation.
