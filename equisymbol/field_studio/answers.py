"""Open questions, optional writing paths and figures on one resident body."""

from hashlib import sha256
from time import perf_counter


def adopt(tasks, profile):
    """Allow task changes only in the original, mutable, single-body studio."""
    from equisymbol.studio_ink.assets import tensors

    key = "ask"
    if not profile.direct:
        raise ValueError("No short-answer state in this release")
    if key not in tasks.deltas:
        state = tensors("direct-questions/ask.safetensors", profile.direct_file)
        ref = tasks.deltas["reader"]
        if set(state) != set(ref) or any(
            (state[k].shape, state[k].dtype) != (v.shape, v.dtype)
            for k, v in ref.items()
        ):
            raise ValueError("Incompatible short-answer update")
        tasks.deltas[key] = state
    tasks.select(key)
    h = sha256()
    for k, p in sorted(tasks.net.delta_state().items()):
        h.update(k.encode())
        h.update(p.numpy().tobytes())
    if h.hexdigest() != profile.direct_state:
        # Never keep a partial or unverified selection.
        tasks.current = None
        tasks.deltas.pop(key, None)
        raise ValueError("The requested short-answer weights could not be restored")
    return profile.direct_file


def strip(tape, record):
    from equisymbol.letter_parts import port

    raw = record["packet"]
    if not raw:
        if record["text"] or record["actions"]:
            raise ValueError("Missing answer marks")
        return None
    posted = port.show_pair(raw, "writer", None)
    if posted.text != record["text"] or list(tape.observed(posted.eqr)) != list(
        record["actions"]
    ):
        raise ValueError("The visible output differs from the sampled marks")
    return posted


def paths_info(tape, paths, choice, ordinal):
    from equisymbol.calculation_paths.choice import choose
    from equisymbol.calculation_paths.runtime import SEED
    from equisymbol.letter_parts.port import stamp

    if choice != choose(paths):
        raise ValueError("Cannot recover the selected writing path")
    rows = []
    for raw in paths:
        item = strip(tape, raw)
        rows.append(
            dict(
                text=item.text if item else "",
                stop=raw["stop"],
                packet=stamp(item.eqr) if item else None,
            )
        )
    return dict(seed=SEED, ordinal=ordinal, paths=rows, **choice)


def generate(body, item, action, profile, ordinal):
    from equisymbol.glyph_studio import profile as fitted
    from equisymbol.studio_ink import assets
    from equisymbol.written_numbers import forms
    from equisymbol.ink_translation.desk import Answer
    from torch import no_grad

    if action not in ("recall", "paths") or not profile.accepts(action):
        raise ValueError("Choose an available writing task")
    if (
        not isinstance(ordinal, int)
        or isinstance(ordinal, bool)
        or not 0 <= ordinal < 2**32
    ):
        raise ValueError("Expected a nonnegative sample number")
    tap = body.standard
    if not body.tasks or body.tasks.net is not tap.net:
        raise RuntimeError("Expected the local writer")
    if action == "recall":
        from equisymbol.direct_questions.forms import Form

        rule = Form(tap.tape)
    else:
        rule = forms.Form(tap.tape, "work")
    problem = rule.open(item.eqr)
    if not problem.within or not any(
        k >= 2 and tap.tape.ink.names[k].strip() for k in problem.marks
    ):
        raise ValueError("Expected a legible question within one writing context")
    start = perf_counter()
    with no_grad():
        writer = forms.Writer(tap.tape, tap.net)
        if action == "recall":
            pin = adopt(body.tasks, profile)
            ink = writer.write([problem])[0]
            why = {"kind": "memory"}
        else:
            from equisymbol.calculation_paths.runtime import write_many

            assets.switch(body.tasks, "work")
            pin = fitted.WRITING["work"]
            replies, choice = write_many(
                tap.net, tap.tape, writer.branches, [problem], [ordinal]
            )[0]
            why = paths_info(tap.tape, replies, choice, ordinal)
            ink = replies[choice["index"]]
        answer = strip(tap.tape, ink)
    info = {k: ink[k] for k in ("actions", "trace", "widths", "stop")}
    status = "limit" if ink["stop"] == "limit" else "answer" if answer else "empty"
    return Answer(
        item,
        None,
        answer,
        dict(
            operation=action,
            status=status,
            parameters=pin,
            extra=why,
            barriers=dict(page=problem.unknown),
            writing_seconds=perf_counter() - start,
            model_positions=len(problem.line),
            writing=info,
        ),
    )


def single(studio, page, action, profile, layout, ordinal):
    from equisymbol.glyph_studio.numerals import opening
    from equisymbol.letter_parts import port
    from equisymbol.studio_ink import desk, typeset

    if layout not in desk.PRINT:
        raise ValueError("Use ordinary single or double column print")
    start = perf_counter()
    with studio.base.lock:
        data, text = opening(page)
        field = studio.observe(data, layout)
        stamp = port.stamp(field.doc.eqr)
        if (text is not None and data != field.doc.eqr) or (
            field.site and field.site["source"] != stamp
        ):
            raise ValueError("Cannot recover the original input marks")
        read = perf_counter() - start
        out = generate(studio.base, field.doc, action, profile, ordinal)
        out.report.update(
            reader=field.camera,
            camera_update=field.key,
            page_cells=field.doc.record["count"],
            field_types=[desk.kind(page)],
            layout=layout,
            picture=field.site,
            picture_unlocated=field.unlocated,
            question_picture=None,
            requested_temporary=False,
            typing={"page": typeset.describe(text, field.doc, False)},
            input_sha256=stamp,
            reply_sha256=port.stamp(out.reply.eqr) if out.reply else None,
            reading_seconds=read,
            seconds=perf_counter() - start,
        )
        return out
