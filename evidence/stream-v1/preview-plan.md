# Following an early checkpoint from pixels to text

The first stored billion-token milestone is step 8,192. Its role is **document continuation**. It has had no conversational training in this run. Demonstrate the distinction by using no assistant delimiter, system prompt or reference lookup.

Open one immutable copy of this file by its SHA-256. Use four new prefixes, in order. Read each prefix from ordinary text and from a rendered line with white margins. No margins, glyph counts or truth strings are supplied to the optical layer. Record the optical text, count exact matches and also compare each observation with its own typed transcript, Unicode point list, byte-symbol list and redundant balanced encoding. All four representations of the same observation must give identical decisions including the stop. Report absolute probability and logit discrepancies between the factored and expanded vocabulary readouts, memory, first free 32-symbol continuations, timing and stop conditions. Fixed greedy decoding, one CPU core, 3 GiB RAM, no swap, 20 minutes. These four constructed interface probes are engineering checks and can inform development.

1. The moon shines at night and
2. 雨停了，我们一起
3. The word telephone comes from
4. 汉字的演变经历了

The separate visual and language evaluations use the registered test data. Public views must show the selected checkpoint, the original readout and any error without intervention.
