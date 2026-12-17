"""Score the frozen page comparison using the question-specific span evaluator.

The registered selection includes the complete original grade driver. Its
selection and prediction checks must still pass. Only the imported article
evaluator changes; its actual source is recorded by the driver.
"""

from pathlib import Path
import sys
from hashlib import sha256

from research.context_words.confirmation import grade as study
from research.reading_confirmation import questions as by_question

DRIVER = "6abc252dcc027618d5f38965183ad64f2064f40e0216808f82d4928b186c1c85"
EVALUATOR = "2f36aa3d78c5495f27862472f35940e63e846b9860c73dfa230854c70dce0acf"


def verify():
    old = Path(study.judge.__file__).read_bytes()
    new = Path(by_question.__file__).read_bytes()
    pattern = b"texts[j], j, passage, truth, visible,"
    if (
        not __debug__
        or sha256(Path(study.__file__).read_bytes()).hexdigest() != DRIVER
        or sha256(new).hexdigest() != EVALUATOR
        or old.count(pattern) != 1
        or old.replace(pattern, pattern.replace(b"truth", b"truth[j]")) != new
    ):
        raise ValueError("Expected only the previously tested question index correction")


def main(native, generator):
    verify()
    original = study.judge
    try:
        study.judge = by_question
        study.main(native, generator)
    finally:
        study.judge = original


if __name__ == "__main__":
    main(*sys.argv[1:])
