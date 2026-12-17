# Can repeated questions preserve the last bit?

[Experiment](protocol.md) · [Camera trial](camera.md) · [New training check](ordered.json) · [Execution](../../../equisymbol/reading_schedule.py) · [Outputs](frozen.json) · [Assessment](result.json)

A visual direction for each mark lets the second question use the original optical computation. Within a phrase, many marks also contribute to the same representation. We replaced two floating-point accumulations at shared destinations by reductions over consecutive runs. A count in integer arithmetic gives each run's length, including empty runs. The linear weights are cast once. The failed camera trace remains out of the comparison.

The corrected schedule passed all 128 training calls. Across all 714 pictured pages (357 articles in two typefaces) it preserved the 1,428 original crops, answers and spellings. The largest probability difference from the original reader was 0.000000656. All 384 later repetitions reproduced this schedule's complete records including probabilities. These counts apply to this machine and these calls.

## Two questions about the same page

The [original comparison](../page-inquiries/) includes 128 English comments and 128 Chinese stories for the main estimate. The new schedule inherits 229 and 241 correct spellings out of 512 per typeface, versus 100 and 110 with Qwen3-VL-2B-Instruct sharing its visual prefix. A reader can return a passage of at most 96 consecutive marks. Qwen can answer questions outside this class.

For timing we kept the previous runs of each comparator. Three timed sweeps used the same 32 bilingual sessions per typeface. Each begins at image bytes and ends with two answers. Columns two through five are milliseconds per question or session, followed by milliseconds per pass. Medians of the components need not add up to the median total. The last three columns divide Qwen's times by ours for the whole pass, median session and restricted pass.

| Print | First | Second | Session | Session p95 | Full pass | Pass ratio | Session ratio | Natural ends |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| sans | 3.62 | 1.19 | 4.82 | 6.10 | 151.18 | 128.50 | 60.57 | 63.09 |
| serif | 3.73 | 1.16 | 4.93 | 5.87 | 155.23 | 152.49 | 86.60 | 80.34 |

The restricted comparison keeps the 24 and 23 sessions where both generator answers ended normally. This subset is defined by the generator's behaviour. The remaining longer decodes make the full pass particularly expensive. It would be misleading to expect a hundredfold saving on a typical request.

Total time fell by 28.0% and 36.3% against opening each page twice. Against the existing open page the reductions were **13.8% and 9.6%**, below the required 20% in both prints. Thus the new implementation misses the joint requirement. Keep the deployed page reader.

Loading the model and preparing the schedule took 4.39 seconds. The linear copies occupied 21,571,336 bytes. Median device storage per open page was 307,008 bytes, with 10,529,800 shared host buffer bytes and peak GPU allocation of 365,550,080 bytes. The prepared copy has no independently fitted weights. Across all four collections the three timed sweeps used 556 J on this board. This includes other board activity but excludes CPU energy. The corresponding previous measurement for keeping the same optical directions was 531 J. The two measurements are single observations.
