# Restoring the original line comparison

The first restoration of the unchanged Pair reader stopped at the comparison with its [earlier receipt](../paired-type/restore.json). That receipt includes both the pooled 384 lines and each group of 192. The new code had only the groups. Even perfect agreement within every group would have failed the dictionary equality check.

We added the missing pooled summary for every camera using the original routine on all 384 lines in each ordering condition. The equality test, inputs, weights and inference were unchanged. All three fits had finished. The first attempt stopped before testing any of those continuations or generating the page answers. Only restoration restarted. The local log of the failed attempt has SHA-256 `290f5b8d3291718b6e21ae3ec1933adb414985b266a00415127634b3bfc1279f`.
