# Field requests on original forms

[Original release](https://github.com/doc-analysis/XFUND/releases/tag/v1.0) · [Question rules](population.md) · [Model comparison](protocol.md) · [Counts and file digests](materials.json)

The seven XFUND training sets contain 1,043 forms. On 1,020 of them a unique visible name is linked to exactly one answer. Those pages supply 12,562 requests. The other annotations include 4,240 occurrences of repeated names, 1,638 questions without a linked answer and 3,022 with multiple answers. A short field name may designate several positions in a table. An instruction that names only the column does not specify which row to return.

The primary evaluation has **4,315 requests on 345 of 350 original forms**. A name is new if its normalized string never occurs as a training question in any of the seven languages. An answer is outside the rightward layout if it is not both to the right of the label and vertically overlapping it. The exchange column counts requests for which a different key on the same form points to a sufficiently distinct area. The two fonts yield the same counts. The last column counts all forms surviving the similarity screen, including those without a request.

| Language | Forms with requests | Requests | New names | Outside rightward layout | Exchanges | Distinct forms |
|---|---:|---:|---:|---:|---:|---:|
| Chinese | 50/50 | 807 | 472 | 95 | 807 | 50 |
| Japanese | 48/50 | 367 | 193 | 71 | 365 | 49 |
| French | 50/50 | 678 | 404 | 109 | 677 | 47 |
| Spanish | 50/50 | 526 | 321 | 193 | 526 | 48 |
| Italian | 50/50 | 778 | 372 | 218 | 778 | 50 |
| German | 47/50 | 416 | 206 | 121 | 413 | 48 |
| Portuguese | 50/50 | 743 | 462 | 365 | 741 | 50 |
| English (transfer) | 47/50 | 445 | 394 | 112 | 443 | 50 |

No evaluation page repeated the training file bytes or decoded color raster. Eight of the 350 XFUND evaluation forms had at least 0.98 correlation at low resolution with a training page. The full set remains primary. [FUNSD](https://guillaumejaume.github.io/FUNSD/) supplies 445 English requests on historical test forms as a separate transfer measure.

The [builder](../../../research/form_queries/data.py) printed two new images of each request, verified all image digests and separated the issued inputs from the reference coordinates. Corpus preparation took 119.65 seconds with one CPU and no swap. The page archives, pictures, names and reference coordinates remain private. These figures establish the population for a visual reading experiment. They do not measure the ability of a model to find a label or follow it to the value.
