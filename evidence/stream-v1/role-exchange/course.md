# Reading the same question in four layouts

[Design](protocol.md) · [Input check](panel.json) · [Training data](course.json) · [Implementation](../../../research/role_exchange/) · [Previous language and vision comparison](../visual-roles/)

The training unit is a passage with two original questions. In one layout the passage answers both in writing. In the opposite layout two independent drawings replace both answers. Either one can change on its own. Each drawing that does not replace its corresponding answer appears on a decoy mark. Each presentation has two illustrations. These are interventions on documents with real questions. A substituted drawing takes the place of its original answer, without claiming the drawing historically means that word.

Each of the 45,842 paired training passages allowed these four interventions. The unchanged label sets contained alternative mentions. Contracting one or more words merged ten alternatives at the same address. Across all 183,368 printed pairs the two questions still had disjoint sets of correct locations. The eight source collections contribute 366,736 training requests per traversal, including 183,368 word answers and 183,368 drawings. The course has 227,876,980 mark positions, 80,900,018 visual runs and 43,262 distinct training drawings. A traversal takes 12,084 updates. Each fit starts from the same [Predict weights](../visual-roles/predict.json) and processes two full traversals.

The main test uses 64 English comments and 64 Chinese stories from a prior intervention on paired drawings. These articles are disjoint from the 80 earlier mixed pages. Two fonts and eight layouts give 2,048 distinct images. The 512 illustration crops are distinct within this set. The same illustration pool also supplies the earlier mixed pages. Neither previously tested text nor these pictures constitute an independent sample of new material.

All observations, placements, outputs and weights stay in the private workspace. Published files give version and content hashes. The preparation routines read prior local datasets, preserve the first accepted rosters and refuse to replace them.
