# Large document scans

The first training projection stopped after writing 2,262 detector inputs. The single-page loader rejected the next scan under its 64,000,000-pixel limit. No optimizer ran and no release was made from those files. The log and incomplete buffers were retained separately.

Five of the 10,194 training annotations describe larger scans, ranging from 67,318,976 to 69,256,929 pixels. The largest is 7,123 × 9,723. The image loader now accepts up to 72,000,000 pixels in every split and in the application. This limit leaves room for the originals within the same process memory ceiling. The detector still sees the complete page at a maximum side of 1,024 pixels, and the reader samples each region from the original resolution.

The next projection starts at the first training page. The roster, training and control conditions, memory limit, sample selection, success criteria and validation plan are unchanged. The original [training procedure](two-resolutions.md) and [geometry census](geometry.json) apply.
