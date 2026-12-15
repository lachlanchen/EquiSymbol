# Longer native answers on one page

The [uncapped reader](../) received no positive example longer than 96 visual cells in 472,448 training presentations. All 13 longer answers in English XQuAD were missed. How much supervision for this boundary exists in the original training material?

Count exact original SQuAD 1.1 and CMRC 2018 training and development intervals, with separate counts for every answer longer than 96 and for questions whose every supplied answer exceeds 96. Check that each original interval addresses the text it claims. Count pages where one question needs a long answer and a second asks for a short one. The complete question and paragraph together must fit the reader's 960-cell window. Count malformed and empty labels separately. Do not join any model reply. Keep wording private.

The source count determines whether a matched same-page intervention is practical. Require at least 512 training and 24 development pages with both lengths in a language to run a paired experiment in that language. The eventual training roster must exclude development exposure by normalized page, long shared run, question and title. A repeated benchmark can diagnose behavior but cannot establish new-source performance.

Limit this count to one CPU core, no GPU, no swap, 5 GiB and 10 minutes.
