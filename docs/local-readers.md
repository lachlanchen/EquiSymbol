# Local readers on the workstation

Run `ilm-paper` or `ilm-search` from the directory with your documents. Each keeps its results local. Pick a new output folder on each invocation. These commands work with the installed project weights and Python environment. A source checkout alone does not include every model.

```bash
ilm-search article.pdf "How was the test set built?" --out passages
ilm-paper article.pdf --question-file question.png --answer --out reading
```

Open the returned evidence alongside the paper. Ranking locates promising excerpts. The optional short answer can be wrong even when the passage is relevant.

## Entry point

From the repository, run `tools/ilm-local search --help` or `tools/ilm-local paper --help`. The two installed names link to the same dispatcher. It finds the code from its own location, keeps relative paths in the caller's directory and launches a single CPU process. The project root is inserted explicitly for imports. The caller's Python search path and home override are excluded. Paper and search each have a 7 GiB memory limit with no process swap. No service or GPU is required.

The workstation uses Python 3.10.13. The earlier `tools/ilm-paper` and `tools/ilm-search` scripts use a startup option that it rejects. The scripts remain as recorded inputs to earlier evaluations. Use the dispatcher above on this installation. Both installed names and the direct dispatcher were checked from an empty working directory.
