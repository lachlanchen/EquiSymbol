# What delays the first pictured reply?

[Plan](protocol.md) · [Recorded calls](profile.json) · [Code](../../../research/desk_opening/) · [Application panel](../field-batches/)

Opening the 4B writer took 41.41 seconds in a fresh process on this workstation, followed by 1.02 seconds for [the pool question](../field-batches/) through device synchronization. We checked both input streams, the quotation, the written answer and its stop against job 7. All four files were identical. The whole run, including imports, readback and closing, used 44.77 seconds of wall time and 26.30 seconds of CPU time on one core, with a measured process group peak of 6.12 GiB and no swap. Peak allocated GPU memory was 9.59 GiB.

The first three file checks together took 13.61 seconds. The extra writing alphabet needed entries from the same embedding table, so the reader verified the entire first shard a second time. This cost another 6.53 seconds. Altogether the four file checks took 20.14 seconds on the wall and 9.35 seconds of CPU time. The reader then had to copy the required weights. These call times describe one run. File cache state and disk contention can change them.

| Operation | Wall s | CPU s | Wall outside recorded children, s |
| --- | ---: | ---: | ---: |
| 0. import | 2.175 | 1.178 | 2.175 |
| 1. lifetime | 42.585 | 25.114 | 0.112 |
| 2. start | 41.421 | 24.505 | 1.864 |
| 3. visual_english | 0.808 | 0.801 | 0.808 |
| 4. visual_table | 0.623 | 0.609 | 0.380 |
| 5. alphabet | 0.243 | 0.236 | 0.243 |
| 6. restore | 29.068 | 16.983 | 11.729 |
| 7. check.config.json | 0.001 | 0.000 | 0.001 |
| 8. check.model.safetensors.index.json | 0.000 | 0.000 | 0.000 |
| 9. model | 0.991 | 0.736 | 0.991 |
| 10. check, shard 1 | 6.731 | 3.231 | 6.731 |
| 11. check, shard 2 | 6.693 | 3.034 | 6.693 |
| 12. check, shard 3 | 0.182 | 0.071 | 0.182 |
| 13. projection | 2.740 | 2.225 | 2.740 |
| 14. branches | 0.034 | 0.027 | 0.034 |
| 15. camera | 0.083 | 0.080 | 0.083 |
| 16. tape | 0.446 | 0.435 | 0.446 |
| 17. writer | 0.004 | 0.004 | 0.004 |
| 18. expand | 1.666 | 1.661 | 0.213 |
| 19. read_letters | 0.098 | 0.098 | 0.098 |
| 20. palette | 0.714 | 0.709 | 0.714 |
| 21. new_paths | 0.180 | 0.180 | 0.180 |
| 22. tape | 0.461 | 0.461 | 0.461 |
| 23. additional | 6.819 | 3.127 | 0.288 |
| 24. check.model.safetensors.index.json | 0.000 | 0.000 | 0.000 |
| 25. check, shard 1 | 6.531 | 3.013 | 6.531 |
| 26. writer | 0.007 | 0.007 | 0.007 |
| 27. question | 1.022 | 0.504 | 1.022 |
| 28. check | 0.030 | 0.029 | 0.030 |

Calls are listed in order of entry. A parent's time includes all its children, so the wall column cannot be summed. The receipt records the parent indices. This observation motivates testing a single read of each shard with the same verification and the same lettering, while keeping the small CPU reader independent of these files.
