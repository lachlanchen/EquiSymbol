# Size of an original photograph

The first [source projection](protocol.md) stopped before producing a roster. An additional size check in the loader rejected a photograph larger than 64 million pixels. A header-only count on the authenticated collection found one such picture in the 2,000 eligible records, a 3,912 by 21,253 RGB JPEG of 8,135,375 bytes. It has 83,141,736 pixels.

The edition-specific loader now admits up to 84 million pixels. Pillow retains its own checks. We decode all original pixels, compare the hash before any resampling, and apply the same fixed visual grid budgets to every request. The public upload path has its own unchanged input limits. There was no model observation, label access in the new transfer collection, or adjustment to the registered sample or assessment.
