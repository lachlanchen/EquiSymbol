# When the drawing chooses the right character and the wrong citation

A four-dimensional update of the writer's own attention scores matched the [full layer](../) on **all 2,048 strict outcomes** for new questions with a reference page. It used 2,945 extra parameters in place of 82,305. On the same replies it lost eight complete answers with a verifiable quotation. Retain the full version for the illustrated option. The smaller update failed two safeguards.

## What counts as an answer

A strict reply begins with the requested character, gives an accepted pronunciation, shows exactly the two requested original pictures in order, passes visual readback without invalid marks and ends naturally. The earlier completion rule allows the name anywhere. The citation column requires that earlier completion plus a matching numbered quotation from the page. Both criteria require the correct page if the writer must find it. The citation test checks textual support. It does not evaluate the truth of the cited material or explanatory quality.

The [new roster](panel.json) has 256 development and 256 test families with two languages and two picture orders per family. At least one requested image per family is new to the illustrated training collection. Both are new in 230 families. We excluded the earlier panels, but 301 of the new families had other material in training. Drawings come from Hanziyuan, EvoBC and OBIMD. Each number below is out of 1,024. The last column uses the earlier questions and their predicted dictionary pages.

| Second emission | Extra weights | Strict dev | Strict test | With citation dev | With citation test | Earlier lookup with citation |
|---|---:|---:|---:|---:|---:|---:|
| Original draft | 0 | 683 | 701 | 712 | 710 | 542 |
| Independent full | 82,305 | 894 | 873 | 890 | 875 | 863 |
| Ordinary rank four | 2,945 | 584 | 588 | 0 | 0 | 0 |
| Writer's own scores | 385 | 708 | 715 | 90 | 69 | 116 |
| Weighted replacement | 2,945 | 576 | 606 | 180 | 224 | 189 |
| Weighted correction | 2,945 | 739 | 745 | 323 | 385 | 325 |
| Distilled correction | 2,945 | 894 | 873 | 889 | 868 | 852 |

On intact pages the distilled correction gained 211 strict replies on development and 172 on test against the original draft, losing none. With 10,000 paired family resamples the respective 95% intervals were +16.70 to +24.80 and +13.18 to +20.61 percentage points. Strict scores on test were 455/512 in English and 418/512 in Chinese. Across the splits the correction gave 773/920 strict replies when both pictures were new and 702/844 when the family was absent from the training collection.

## The counting unit matters

Across 5,120 requests the new policies kept all 34,666 original copy actions and 5,120 stops. At 52,758 drawn positions a common gate requested a single new copy. It kept 5,810 other drawings. A changed position can put a plausible mark into a quote and invalidate the citation. On the development pages, distillation gained one citation and lost two. On test it lost seven and gained none. The test difference was −0.68 percentage points with a paired interval of −1.46 to −0.10. The [predefined lower limit](protocol.md) had to exceed −1. On the earlier lookup the total fell by eleven where ten were allowed. Both smaller and full versions still gave 871 complete replies there.

Rotating pictures under unchanged captions checks whether a reply follows the displayed source. These pages do not document real historical forms. Distilled and full versions each earned 892 and 878 strict replies on these two splits, with 887 and 874 cited completions for distilled versus 888 and 880 for full. A pass on this intervention cannot replace the citation test.

## What changed in training

The full head learns a second distribution over positions. The [derivation](derivation.md) removes an unobservable constant on each page and fits a small update around the existing position weights. On training data a four-dimensional correction captured 89.1% of the weighted matrix energy. The analytical correction alone lost most citations. We therefore trained just its 2,560 scalars to match the full conditional distribution, keeping the original pen and 385-parameter gate frozen. The teacher was another component of this writer. The [three passes](fit.json) covered 129,440 examples each with 4,232 updates. On a fixed training pass the resulting correction picked the teacher's address 474,635 times in 485,727 opportunities. Ordinary truncation agreed 218,487 times.

The [training record](training.md) includes the earlier batch-sensitive failure and [independent calibration](calibration.json). One successful fit took 201.0 seconds including the moment and diagnostic passes on one RTX 4090 D. The [seven-way emission](freeze.json) took 591.5 seconds, including 94.06 seconds attributed to joint drafting and 2.40 and 1.72 seconds respectively to the full and distilled second emissions. The recorded board counters moved by 56.00 and 51.63 kJ on the fit and emission intervals. These include unrelated board activity and exclude the host, failed runs and other stages. The 27.9-fold saving applies only to extra parameters. The original 54.75 million writer parameters, image encoder, readback and external index remain. Reapplying the shared position head also costs computation.

The [frozen readbacks](interpretation.json), [graded events](grades.jsonl.gz), [family comparisons](result.json) and [separate recount](recount.json) cover both projections of all 35,840 answers and 440 intervals. Both projections see the same output pixels. The intervals are unadjusted across comparisons. Source and response archives stay private.
