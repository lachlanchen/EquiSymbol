# Distinct weights on the reading and writing paths

[Design](protocol.md) · [Implementation](../../../equisymbol/tied_writing.py)

A first constructor check found **256 fewer** parameters than projected. The last page normalization has a gain and a bias per coordinate. Both shrink from 512 to 384 entries. The projection budget used the older count. Only the count changes.

| Part | Learned scalars |
|:--|--:|
| Eight writing layers, also used to read | 15,343,104 |
| Other writer weights including the pen | 1,280,742 |
| Eight sets of four low-rank differences | 1,572,864 |
| Normalization within those blocks | 6,144 |
| Optical input and structural flags | 132,992 |
| Input and output projections | 589,824 |
| Bypass and remaining normalization | 34,048 |
| **Total trained together** | **18,959,718** |

The original decoder is retained. Both actions and visible glyph feedback start with their trained weights. The writing path alone owns the shared matrices. The page additionally uses 2,335,872 parameters. A checkpoint constructed with the original 37,729 pictures occupied 75,856,512 bytes excluding the pictures. The initial rank-384 factorization discarded 8.74478 of 251.54254 units of squared Frobenius norm in the separation map. This number describes a linear map before training. It cannot predict answer accuracy.

The planned deployment also counts 908,352 optical encoder parameters, 671,813 line-camera parameters, 132,480 earlier projection parameters for camera keys and 460,117 parameters to read the output. Together these would amount to **21,132,480** learned scalars. Verify the complete installation independently. Include the original palette and any stored camera keys in byte counts. Teacher computation, fitting costs, evidence selection and response quality require separate comparisons.
