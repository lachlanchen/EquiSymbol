# Reading a local PDF outside the project directory

The installed reader takes the path to a trusted document, one or more questions and a new output directory. For example, a document named `paper.pdf` in the current folder can be read with

```sh
ilm-search paper.pdf "Which dataset was used?" --answer --out "reading results"
```

Each numbered directory contains a reading, the locations of the selected passages and the drawings. Check a proposed short answer against the source. Omit `--answer` to get the reading list alone. An alternative command, `ilm-paper`, uses the earlier camera. For longer files give it a range such as `--first 1 --last 12`.

## Six installed calls

All commands ran from separate directories, with relative filenames containing spaces. Earlier installations rejected a Python startup flag. The first replacement then failed to resolve a model weight outside the repository. The entry point now resolves only document and output paths against the caller’s directory before it loads the learned weights.

Each row below covers eight questions on each of the [three original reports](../printed-lines/application.md). Joint credit requires an exact answer and a first-ranked page in the accepted set. All 24 questions remain in each denominator, including those concerning later pages in a restricted run.

| Command | Pages read | Answers returned | First page | In five hits | Exact | Joint | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ilm-search | 117 | 24 | 10 | 14 | 10 | 7 | 189.94 |
| ilm-paper | 36 | 23 | 5 | 11 | 4 | 1 | 374.34 |

The [verification](result.json) matched the full search to every earlier answer, glyph file and ranked location. Wall times include loading the model separately for each PDF. Child processes have their own memory scopes. The figures in the parent receipt exclude their memory. These are familiar requests with different page limits for the two commands, so the comparison tests the installation. See the [sampling and replay rules](protocol.md).
