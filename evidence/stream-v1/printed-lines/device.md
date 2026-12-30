# Device check

The first preflight stopped at the initial training diagnostic. The local CTC implementation required the labels and scores on the same device. No optimizer step ran. The second invocation places packed labels on the scoring device as long integers. The label values, lengths, batch order and models are unchanged. Only the fresh preflight can qualify the training runs.
