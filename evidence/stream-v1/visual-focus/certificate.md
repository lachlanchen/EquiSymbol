# When does learning the position suffice?

This audit follows the [paired decision](protocol.md). Keep every emitted ink sample and grade fixed. The point loss supervises the address of a cell, whereas the matcher needs a position in pixels. A global sum of many weak local probabilities may choose to act even when no location is reliable.

Let p be the probability of the correct grid cell, including the null alternative in the denominator. Let e be the larger absolute coordinate error of that site's continuous prediction. If p exceeds one half, this site is the unique mode and the gate is open. Each coordinate entering the local average is within eight pixels of the mode. The location error is at most

$$ e + 8(1-p). $$

Indeed the weight of all other included sites is M − p, where M is the mass included by the local average. Dividing by M gives at most 1 − p. The bound also follows from the correct cell's negative log probability by setting p = exp(−loss). No assumption of calibrated probabilities is needed. A high total point mass alone has no such implication. A dominant wrong cell can have arbitrarily little mass at the target.

An error of at most five on each axis puts the rounded target inside the full search radius of seven. A nomination at a displacement in {−4, −2, 0, 2, 4}² can come within two pixels per axis. Coverage of the centre is not identification. The thumbnail may miss the name, the correct inscription might resemble another, or the returned page may be read incorrectly.

After the joint output seal and original scoring, replay only the frozen position network in the same precision and batch geometry. Check each crop and compare the sufficient condition to measured position, correct heading and complete quotation on all character requests. Always include the real historical insertions as a separate localization task. Use a numerical slack of 0.0001 pixels and exclude a band of 0.00001 around the mass threshold from any reported sufficient count. Report strong competing locations, unresolved cases and accurate points with wrong addresses. Keep outputs, thresholds and the order of the books fixed. This is an after-the-fact bound with labelled points. It cannot certify a new question without its true location.

Run the audit on one device for at most 30 minutes with 20 GiB of host memory and zero swap. Keep per-image predictions private.
