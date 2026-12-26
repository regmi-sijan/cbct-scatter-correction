"""The example must refuse phantoms that cannot be scanned, and accept its own."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import example  # noqa: E402
from cbct_scatter import phantoms  # noqa: E402
from cbct_scatter.phantoms import Cylinder, Phantom  # noqa: E402


def test_good_phantoms_are_accepted():
    for phantom in (example.MY_PHANTOM, *phantoms.unlike_phantoms().values()):
        example.check(phantom)


@pytest.mark.parametrize("phantom", [
    Phantom(Cylinder("water", 140.0)),                                                                    # too wide
    Phantom(Cylinder("water", 100.0), (Cylinder("bone", 20.0, 90.0, 0.0),)),                              # rod sticks out
    Phantom(Cylinder("water", 100.0), (Cylinder("bone", 20.0, 0.0, 0.0), Cylinder("fat", 20.0, 30.0, 0.0))),  # rods overlap
])
def test_bad_phantoms_are_refused(phantom):
    with pytest.raises(SystemExit):
        example.check(phantom)


def test_scatter_of_another_phantom_is_not_used_again(tmp_path):
    import json
    from dataclasses import asdict

    folder = tmp_path / "scatter"
    folder.mkdir()
    (folder / "phantoms.json").write_text(json.dumps(dict(my_phantom=asdict(example.MY_PHANTOM))))
    example.forget_old_scatter(folder, "my_phantom", example.MY_PHANTOM)
    assert folder.exists()
    example.forget_old_scatter(folder, "my_phantom", Phantom(Cylinder("water", 90.0)))
    assert not folder.exists()


def test_every_script_in_the_documents_exists():
    import re

    for page in ("README.md", "docs/install_and_use.md", "docs/workflow.md"):
        for name in re.findall(r"scripts/(\w+\.py)", (ROOT / page).read_text()):
            assert (ROOT / "scripts" / name).exists(), f"{page}: {name}"
