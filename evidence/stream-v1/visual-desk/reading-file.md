# A reading that opens after the program closes

The [visual reader](protocol.md) returns packets, evidence locations and PNGs. After closing the window a reader can still want to compare the answer with the same page, take its glyphs elsewhere or open an earlier bookmark. An HTML export must work independently of the Python environment, application process, network and browser state.

## Before the application check

Export a single reading on demand. Include the source picture, available question views, answer marks or an explicit refusal, the reader's chosen locations and a downloadable record. Include the original page image for a character lookup. Show when a spelling is unavailable. Carry the exact mark streams, their hashes, any visible framing and the unreduced bookmark when present. Include no unrelated conversation, code to execute or external requests. Display the privacy notice before export. Reject a file larger than 48 MiB and retain access to the individual streams.

Use the ordinary installed desk. On the first published sample keep its first and second answers. Reopen the first export without a network connection, download its EQG and send those bytes as the next page. Also take the first English conversation bookmark on the sample, the first issued history query with an unidentified drawing, the first pictured calculation success and the first Chinese pictured refusal in the [bilingual sample](../bilingual-desk/). Retain failures. Use the same orders as the application checks. No new correctness grades.

After the desk exits, open each file in a fresh browser context with networking disabled. Check that every inline image is a returned PNG. Compare location boxes and visible marks with the original record, including references to nonconsecutive numbers. Open the downloads, compare every corresponding hash, decode the actual EQG cells and check each against the page pixels. Compare the saved state and focus PNG when present. Test both a wide display and a phone layout, and both display languages. Keep all book and corpus examples private. Only the previously published sample may supply public answer files.

Run the application and the independent check under the same [local limits](protocol.md). Success here establishes preservation of a particular model reading. It cannot validate the answer's meaning.
