# Returning an inspection region to the reader

[Spatial study](protocol.md) · [Output law](method.md) · [Equilibrium](stability.md) · [Photograph](coffee.png)

A pictured answer can contain two independent objects. The first is the model's writing, an editable sequence of visual decisions with a spelling when the marks permit it. The second is a selection from the original page, including any unfamiliar shape the mask retains. The two travel in separate EquiSymbol packets. A mask may be empty, incomplete or unrelated to a correct answer.

## Public examples fixed before fitting

Use Rachel Michetti's [coffee photograph, released under CC0 in scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee). Keep the entire original 600 by 400 frame, with SHA-256 `cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7`. Ask the following three questions separately.

1. What utensil is next to the cup?
2. What color is the inside of the cup?
3. 咖啡杯放在什么颜色的碟子上？

Then use the [published page of two tables](../sightline/article.png) and the [first two table questions](../sightline/illustration.md).

4. How many Chinese drawing requests did Convolution get right?
5. In the row Pictures first, what was the adapted cost in ms?

These five illustrations are selected for inspection. The images and their contents were known before the requests were written. The expected readings are spoon, white or cream, red or reddish brown, 53 and 63.4. Preserve each full reply, every mask and all selected regions, even when an answer or a location is wrong. Repeat the first question from the saved question glyphs, the printed question raster, and with the spelling supplied directly. Reuse the first selected crop as a new page if present and ask “What do you see?” Keep changes in responses and mark any difference between the input presentations. Neither this small sample nor the published training run establishes a general level of performance on Chinese photographs.

## Application check

On the first four validation photos in annotation order, send their questions through the ordinary application with the short-phrase setting, compare all answer decisions and masks against the frozen batch, and inspect the recovered bytes. These private calls test the release path and readback only. Do not release user images, questions or answers. Take the measurements after the paired scores, using one GPU with the same 94% memory allowance, one host core, a 20 GiB host limit, zero swap and a 30-minute ceiling. The ordinary reader continues to operate without a region model.
