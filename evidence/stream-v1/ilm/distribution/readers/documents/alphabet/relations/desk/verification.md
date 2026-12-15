# A local collection, a question, and the resulting ink

Version 0.5.0 includes the page reader, masked prediction and the reversible ink
layer. A clean installation cannot select a title in a new collection, follow
that reference to a document and return the observed title pixels. These
capabilities have been tested in the source tree. Add a public interface to
the existing learned selector and the full citation correction, allowing a
caller to supply a collection of their own. Keep optical substitution opt-in.
Include the selector and correction weights. Keep the large feedback writer,
licensed records, training data and all questions outside the package.

## Checks before release

Build two identical wheels from source. Check every installed file against the
wheel and its manifests. Recheck the first five releases, including lookup,
reading, writing, prediction, training, stream interchange, photographs, cell
classes, the external tokenizer when present and their earlier fixtures. Require
unchanged results and all previous weight bytes. Keep the package below 30 MiB.

Run the same additional requests on the source and installed package in isolated
processes outside the project. Deny network use and access to the source tree
from the installed copy. Supply the external writer by read-only hard links in
the run directory. Test a new small collection, a missing entry, anonymous
stream replay, external image input with matching, source region recovery, raw
input with no substitution, and the complete output including provenance from
the illustrated request for 山. Verify the actual question, page, ink, lifted
addresses, stop and draft where applicable, without an answer key or score
for usefulness. The 山 page comes from the fixed training collection and is
provided as anonymous pixels. Keep only hashes for externally supplied records.

One CPU core, 5 GiB, no swap, 30 minutes. Release locally on exact parity and
all guard checks. On failure retain version 0.5.0 until the problem is fixed
and the entire suite passes. Passing establishes installation and replay
only. The separate held comparisons determine the quality of the reader and
writer.
