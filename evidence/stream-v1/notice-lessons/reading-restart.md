# Recovering the source strip

The first evaluation process stopped in the first block of pictured questions while serialising the original reader's quotation. Its `Operand` stores the selected ink in `source`. The exporter requested `evidence`, an attribute of the lower-level page reply. We corrected that field access and checked the original reader's quotation and calculation cases in [a fixture](../../../tests/test_notice_scores.py).

The stopped process produced neither a permanent predictions file nor a grade. Its log has SHA-256 `8e46a1fedb138f20e571c1d6402d807fc9198c0b6305ff6338feaa1394d85713`. Both training runs had already finished. The new reading starts from the first input with the same two terminal updates, the same original reader, the same registration and all the planned controls. The reported cost of completed evaluation excludes the interrupted start.

## A check before reference access

The next run finished all 7,618 paired requests. The physical check rejected it before the first grade. In [the exporter at a841dcd9](https://github.com/lachlanchen/EquiSymbol/blob/a841dcd929da200a83038d549c1cfc04f533e22e/research/notice_lessons/emit.py) the untrained selector could propose a long interval. It exceeded the predeclared limit of 96 on 773 requests. The original and limited controls stayed within bounds. We kept the [ineligible run](unrestricted-initial.json) and its two private archives. The error log has SHA-256 `efd6aa42006d21a49fc3bc82ef5f4aecfbed4ee1ef9e0893e347ea28d6eb38c6`.

The corrected exporter passes the short-range flag to the initial selector and checks the bound before it returns. We repeat the reading from the same two fitted states and same inputs. Before grading we require identical recorded answers for all four unaffected systems, including probabilities, locations and the byte addresses of every glyph stream. The original physical check still applies to every answer. We report the costs of the completed runs separately.

## Which values are reproducible?

The extra bitwise comparison above **failed for probabilities**. The first log of that failure has SHA-256 `5be2ab66e07f7f4d75c485c1d0750254969ed89f72fc49d06023bb95223a432d`. The corrected export had already finished, and both prediction archives remain unchanged. The largest absolute difference among the four unaffected readers was 0.000001669. Every other field for every one of those 30,472 decisions matched exactly. We do not claim a cause of the numeric discrepancy.

Before accessing the answer keys we separated this reproducibility check from the registered physical and answer checks. The [verification](../../../research/notice_lessons/freeze.py) records the number and size of probability differences by reader and input. It rejects any disagreement in any other field for the four readers. It also verifies every earlier short decision in Initial, whose probability has a different denominator after restricting its range. We use only the corrected, simultaneous five-reader run for assessment. Neither the [scorer](../../../research/notice_lessons/grade.py) nor the [independent recount](../../../research/notice_lessons/verify.py) uses a reported probability. The original registration, both fits, every selected location and every output packet are unchanged.
