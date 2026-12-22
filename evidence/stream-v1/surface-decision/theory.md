# The most likely site can be the wrong glyph

[Protocol](protocol.md) · [Proof in Lean 4.12](../../../research/formal/SurfaceDecision.lean) · [Kernel check](proof.json)

A network gives a distribution on places to look. One physical word can cover several of those places. The decision to return a mark depends on the size and shape of a tolerable error. Choosing the most probable site tacitly assigns no credit to a second site, however similar their marks.

Let $n\ge2$ sites have weights $p_i\ge0$ with total $T>0$. Each site supplies an available action. An action $a$ covers site $i$ if the two predicted rectangles pass the required physical test. Write $d(a,i)=0$ for a hit and $1$ for a miss. This relation is symmetric and each site covers itself. The unnormalised risk is $R(a)=\sum_i p_i d(a,i)$. Returning the rectangle with the most mass on covered sites minimises $R$. We never average its pixels with another word's pixels.

## A sharp price for choosing the peak

For any maximum-weight site $a$ and any action $b$,

$$
 \frac{R(a)-R(b)}{T}\le\frac{n-2}{n-1}.
$$

For $a=b$ this is immediate. Otherwise the contribution to the difference from $a$ and $b$ together is at most zero by symmetry and $p_a\ge p_b$. The remaining $n-2$ sites contribute at most $(n-2)p_a$. Also the excess is at most $T-p_a$ since $a$ covers itself. Add the first bound to $n-2$ times the second.

This bound holds with equality for actual axis-aligned rectangles. Let $m=n-2$. Use unit height, common baseline and width four. At left edge zero put one vote of weight one. At left edge one put an available action with weight zero. At left edge two put $m$ votes, each of weight one. An end and the middle overlap by three fifths of their hull. The two ends overlap by only one third. The first action is a mode, with risk $m$. The middle has risk zero. The loss difference divided by the total is $m/(m+1)$. An arbitrarily small perturbation can make the first site the unique mode, with all weights positive and a gap approaching the same limit. The example uses repeated shapes. Distinct addresses are allowed to predict the same word.

Lean proves the general inequality and the attaining family at every size in **modal_regret** and **tight**. This worst case makes the distinction worth measuring. It is not an estimated effect for photographs.

## From proxy truth to a real source

Actual truth can be a rotated quadrilateral that no site predicted. Consider a coupling of the real and predicted targets on a common finite index set. A target pair disagrees if any available action passes on one target and fails on the other. Let $D$ be the total weight of those pairs. Only a change of credit matters. A shift in a corner with no threshold crossing need not cost anything.

If $\hat a$ minimises proxy risk with rounded-down weights $0\le q_i\le p_i$, then for every $b$,

$$
 R_{\rm true}(\hat a)-R_{\rm true}(b)\le 2D+\sum_i(p_i-q_i).
$$

Changing the target costs at most $D$ on each action. Rounding can only reduce the proxy risk. The charge for rounding is needed once, on $\hat a$. The formal statement **proxy_regret** uses no assumptions about the candidate geometry. One may split a site's mass over several outcomes when forming the coupling, splitting its rounded weight proportionally. Without a coupling with small $D$, the bound does not ensure a better action on real data.

On each input we take the positive peak as unit weight. Set $p_i$ to the stored binary64 exponential of each shifted score. Apply $\lfloor 2^{48}p_i\rfloor$ and sum these integers exactly. The total is at most $6400\times2^{48}<2^{61}$. After rescaling, the regret charge from truncation alone divided by $T$ is below $6400/2^{48}$, about $2.28\times10^{-11}$. This calculation concerns decisions under these measured exponentials. It bounds neither changes in a neural forward pass nor the unknown $D$.

## Exact geometry without a polygon library

For two axis-aligned rectangles write their widths $w,W$, heights $h,H$ and positive projection overlaps $x,y$. Disjoint projections fail immediately. Let $B=w+W-x$ and $C=h+H-y$ be the enclosing dimensions. Twice the convex hull area equals

$$
 K=B(h+H)+C(w+W)-wH-Wh .
$$

To see this, consider the enclosing rectangle. At each corner, either one of the original rectangles attains both extremes, or a segment joining adjacent extreme vertices cuts off a right triangle. For example, if the leftmost edge and topmost edge belong to different rectangles, the triangle legs are the absolute differences between their left coordinates and between their top coordinates. Joining these outer edges and segments gives the convex boundary. If $a,b$ are the signed differences of left and right edges and $c,d$ those of the two vertical extremes, twice the omitted area is

$$
 [-ac]_+ + [ad]_+ + [bc]_+ + [-bd]_+
 = \tfrac12\left((|a|+|b|)(|c|+|d|)-(b-a)(d-c)\right).
$$

Subtract from $2BC$. Substituting the widths and heights gives $K$. The **area** theorem certifies this reduction of the corner formula. The identification of the triangles with the planar hull is the geometric argument above. We also compare to independently constructed hulls in the executable tests.

The released criterion requires $4xy\ge K$. The hull exceeds or equals the union because the excess in doubled area is
$(w-x)(H-y)+(W-x)(h-y)\ge0$.
The union contains a horizontal strip of area $By$, giving the necessary condition $3x\ge w+W$. Likewise $3y\ge h+H$. With equal vertical projections, the horizontal test alone is exact. A hit forces the centre of each rectangle inside the other along both axes. These facts give a cheap rejection in the reader and an independent range-search check. See **extra**, **project**, **equal_heights** and **centre**.

## Stopping a losing action

Visit actions in decreasing logit order with raster ties. For each, visit putative truths in the same order and add their weights on misses. Stop as soon as this partial loss reaches the smallest complete loss already seen. Loss cannot decrease, and an earlier action wins equal losses. A competitor may stop at a different position from every other one. The certificate **certified** compares each partial loss to the eventual winner using this tie priority. **attain** shows that the lower bound itself can be attained with arbitrary unseen binary losses. Rectangle geometry can make a stronger bound possible. We include all sites as actions even if many have negligible weight. The worst case remains quadratic.

This check and the [recogniser's stopping rule](../visual-competition/) concern different operations. The former saves pairwise geometric tests. The latter can avoid calling a second network. Neither certifies what the photograph means.
