"""The CLI must reject a study if even one qualification is absent."""

from radial import capture_line as camera


def study():
    passed = dict.fromkeys(
        (
            "pair",
            "squeezed",
            "long",
            "native",
            "variable",
            "aspect",
            "whole",
            "pages",
            "accepted_reconstructed",
            "singles",
        ),
        True,
    )
    checks = {tag: dict(pitch=dict(passed)) for tag in ("repeat", "additional", "unassigned")}
    checks["repeat"]["pitch"]["book"] = True
    pages = {k: dict(pitch=0) for k in ("book", "paragraph", "page")}
    return dict(eligible=True, checks=checks, pages=pages)


def test_each_failure_or_missing_check_refuses_admission():
    assert camera.admissible(study())
    for tag, methods in study()["checks"].items():
        for key in methods["pitch"]:
            sample = study()
            sample["checks"][tag]["pitch"][key] = False
            assert not camera.admissible(sample)
            del sample["checks"][tag]["pitch"][key]
            assert not camera.admissible(sample)
        sample = study()
        del sample["checks"][tag]
        assert not camera.admissible(sample)


def test_any_new_false_positive_on_normal_page_matters():
    for tag in study()["pages"]:
        sample = study()
        sample["pages"][tag]["pitch"] = 1
        assert not camera.admissible(sample)
        del sample["pages"][tag]
        assert not camera.admissible(sample)
    assert not camera.admissible(dict(study(), eligible=False))
