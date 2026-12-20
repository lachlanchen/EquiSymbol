# From the camera to the conversation

[Input design](camera.md) · [Primary print comparison](protocol.md) · [Sampling and scoring](method.md) · [Prior mixed conversation](../mixed-reading/examples/)

## Operational question

A visual reader must work when someone asks one question. A batch can propose a different answer from a single request. The laboratory's [earlier single reader](../visual-input/) matched seven of twelve batch replies exactly. Measure the whole interaction with the deployed writer including the optical step, the glyph feedback and any reading errors. The optical suggestion must not overwrite the photographed page.

## Single requests

Before inspecting the print outcomes, take the first 16 new questions in the fixed test order in each of the three collections, each with both prints. Render again from the source manifest and require exact original image bytes. Do not use results to choose the rows. Use the same prediction update on the same frozen backbone with the regular replay engine. For each picture compare the following four executions of the public API in alternating cyclic order, beginning with the first execution on the first picture.

* The original visual path without character analysis.
* The same visual path also lifting the characters for later inspection.
* The predicted choice from the separate training examples with the entire character layer active.
* The fixed combined input showing the photo and possible reading together.

For the picked reading, require exact agreement with the pre-answer features, scores and choice before generation. Reopen the public packet of physical cuts and proposed writing, recover the original positioned page and compare original marks, displayed answer, text, stops and feedback. Never repair an answer that did not reproduce a batch answer. Report the fraction reproduced and individual performance on complete paired prints separately. Measure total time from picture bytes through answer packaging. If the additional layer changes a decision on the original visual path suspend the default extension. An unobserved failure of optical processing is not an acceptable fallback.

## Everyday examples

Type or photograph these independent demonstration prompts. Render plain and altered type for photographs, using the same font and camera settings as in the primary comparison with damage level 13. Supply them in this order. A developer chose the wording, so the examples cannot establish general accuracy. Keep the failures.

1. “Six buses carry 24 people each. At the station 19 people leave. How many people are left? Give only the number.”
2. “书架上有三层，每层放十八本书。借走了七本，还剩几本？只写数字。”
3. “Translate this sentence into English. 雨停后，孩子们回到了操场。”
4. “请把这句话译成中文。The gate was closed before the last train arrived.”
5. “When does a plant release oxygen during photosynthesis? A. When it splits water B. When it absorbs soil C. Only when it has no light. Give only the letter.”
6. “请用一句话解释汉字「木」早期的形状。”

Allow up to 128 decisions per example. Use the ordinary typed and photo paths, the selector on both photos and the proposed marks with no picture. Compare typing with reloading the anonymous typed strip and the equivalent token path. Use the actual browser to send the first two typed prompts and one altered photograph for each. Save both streams of marks from the latter and ask again from the proposed glyphs. Bind all examples, judge no open text using a string metric and publish the original outputs. Include one screen in each language. Show the distinct optical, language and feedback roles. Keep the local demonstration offline and stop the validation service afterwards.

## Resources

Use a single CPU and GPU 0, zero swap, 20 GiB host memory and 19 GiB of allocated device memory for at most two hours. Use one reader at a time. The same data, weights, output law and optical network apply to all four paths. This is a repeated engineering check. It does not change a decision in the primary study.
