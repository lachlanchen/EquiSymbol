# Which ink on the page answers a visual request?

[Population and metrics](population.md) · [Original data](https://github.com/doc-analysis/XFUND/releases/tag/v1.0) · [Related question formulation](https://arxiv.org/abs/2304.07957) · [Earlier form reader](../forms/)

## Why return a region?

A text decoder commits to a sequence of spellings even if a user needs an exact image. On 149 earlier English training forms the best of three optical routes had mean word F1 of 46.2%. Instead of making a complete transcription a prerequisite for reading, learn to follow a visual request to the correct position. A single returned region can contain several letters, numbers or unfamiliar marks. It remains one addressable visual cell until a later layer chooses to segment it.

## A shared page and two uncertain addresses

A convolutional camera proposes rectangular regions at one quarter of the input resolution. It predicts an object score, the offset and extent and four role scores. Use the complete image with aspect retained inside a 1024-pixel square. Return at most 192 regions with local-maximum suppression. A strip encoder compares a new printed name with each of the proposal images. It learns from the original training questions, matched with independently rendered strips. Use paired views, changing scale, color, horizontal spacing and cut boundaries. Use the same code for every language. Classification of Unicode and recovery of the text from a strip are unnecessary.

The request gives a distribution over fields. A second model produces a row-normalized matrix linking each field to possible values. It uses the same physical proposals, spatial relations and a representation of other marks on the page. A question occupies no position in the form until the network finds its ink. Sum the posterior over the intermediate field. Return the most probable value as an address. Keep the intermediate most likely field, the contribution of each route to the returned value and the original color pixels. A different presentation of the same question can use the same page state. No previous query, page annotation, prior language label or list of good responses may be carried over. A missing proposal or an unreturned value fails.

## Learning and frozen controls

Fit the camera once on all seven training collections. Include all valid training entity boxes. Fit the strip encoder on their nonempty question names and original question regions. Fit the links from the training pairs. All fits start from random initialization. Supply no OCR results, validation questions, externally trained network weights, voice prompts or answers at inference. Register exact architecture, sampling and checkpoints separately before fitting. Do not fit a second version after viewing its evaluation. At most two million learned entries for the camera, encoder and links together. Report auxiliary runtime storage and clocks separately.

Compare the marginal decision with the following controls, on identical detected regions, without additional fitting.

* Condition on only the most probable key, then take its most probable value. Measure where integrating over addresses helps or hurts.
* From that same key, select the closest rightward value with positive vertical overlap. When none exists take the closest distinct value. Use predicted answer roles, falling back to all other proposals if the answer set is empty. Measure center distance in the original plane.
* Replace the query by the empty request, then by a different pictured field on the same form under the [exchange rule](population.md). These are full interventions. Always score against the first request.
* Report separate upper bounds from membership of a matching question and a matching answer among the proposed regions. Use the best overlap only for these ceilings.

## Claims and execution

For each print require a positive lower interval limit over the rightward rule, the empty request and the exchange control. Require mean page accuracy of at least 50% across the seven languages and 35% in each language. Require positive lower limits over exchange and the rightward rule also on new question names and on fields with a value outside the rightward layout. Report empty groups as unavailable and fail their gate. Use the paired resampling in the population plan. Only credit marginalization itself if it beats the single-key rule with a positive paired lower limit for each print. Keep the overall usefulness test independent of that attribution. Treat transfer to FUNSD as a separate measurement.

The compact method is experimental. Do not use this region-only comparison to claim a hundredfold speed improvement in text generation, general language understanding or exact spelling. Keep the existing visual reader unchanged if utility fails. Register training and verification below 19 GiB on one 4090 D, one CPU, 20 GiB host memory with swap disabled, no more than 90 minutes per fit or prediction pass. Allow up to 8 GiB, one CPU and no swap for 90 minutes per offline step. No third-party documents or extracted names in examples or receipts.
