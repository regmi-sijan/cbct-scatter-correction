"""The numbers in the README and in the technical note must be the numbers in results/.

Every table row and every statement with a number is written here again from the saved results
and the scan settings, and must stand in the text. Then all of them are removed. No number in
digits may be left over, so an added row or sentence with a number makes a test fail.

Not checked: numbers written as words, the reference list of the note, and the few install facts
in INSTALL_FACTS (disk space, time), which were measured by hand and are not saved in results/.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from cbct_scatter import config as c, corrections, phantoms  # noqa: E402


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


RESULT = saved("stage6/stage6.json")
METHODS = RESULT["summary"]["methods"]
GAIN = RESULT["summary"]["differences"]["rms_hu"]["kernel_minus_network"]
README = (ROOT / "README.md").read_text()
NOTE = (ROOT / "docs" / "technical_note" / "technical_note.tex").read_text()


def row(text, start, separator):
    """The numbers of the table row that begins with this text."""
    line = next(line for line in text.splitlines() if line.strip().startswith(start))
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", line.replace("\\textbf", "").split(separator, 1 if separator == "&" else 2)[-1])]


def rounded(*values):
    return [float(f"{value:.0f}") for value in values]


def test_main_table():
    names = {"none": ("| No correction", "No correction &"), "constant": ("| Constant", "Constant &"),
             "kernel": ("| Kernel", "Kernel &"), "network": ("| **Small neural network", "Network &")}
    for method, (in_readme, in_note) in names.items():
        m = METHODS[method]
        rms, voxel, noisy = m["rms_hu"]["mean"], m["largest_voxel_hu"], m["rms_hu_with_quantum_noise"]["mean"]
        assert row(README, in_readme, "|") == rounded(rms, voxel, noisy)
        assert row(NOTE, in_note, "&") == rounded(rms, voxel, m["uneven_hu"]["mean"], m["cnr_percent"]["mean"], noisy)


def test_gain_and_interval():
    low, high = GAIN["interval_95"]
    assert f"by {GAIN['mean']:.1f} HU on average (95% interval {low:.1f} to {high:.1f})" in README
    assert f"{GAIN['mean']:.1f}~HU (95\\% interval {low:.1f} to {high:.1f}" in NOTE
    assert min(GAIN["each_phantom"]) > 0  # "on all 10 phantoms"


def test_unlike_phantoms():
    for item in RESULT["unlike_phantoms"]:
        name = item["name"].removeprefix("unlike_").capitalize()
        expected = rounded(*(item["mean"][m]["rms_hu"] for m in ("none", "constant", "kernel", "network")))
        assert row(NOTE, f"{name} &", "&")[-4:] == expected
    assert sum(item["network_fails"] for item in RESULT["unlike_phantoms"]) == 3


def rounded_up(value, digits):
    """The bound in "within 0.8%": the next higher value with this many digits."""
    return f"{math.ceil(abs(value) * 10**digits) / 10**digits:.{digits}f}"


def facts():
    """The numbers of the statements, all from saved results, scan settings and phantoms."""
    s1, s2, s3 = (saved(f"stage{k}/stage{k}.json") for k in (1, 2, 3))
    s4, s5, shares = saved("stage4/stage4.json"), saved("stage5/stage5.json"), saved("stage6/failures.json")
    groups, unlike, tests = phantoms.phantom_set(), phantoms.unlike_phantoms(), RESULT["test_phantoms"]
    train_like = [p for group in groups.values() for p in group] + phantoms.extra_test_phantoms()
    diameters, rods = [p.body.radius / 5 for p in train_like], [len(p.inserts) for p in train_like]  # cm, number
    lost = [t for t in tests if t["network_fails"]]
    by_name = {t["name"]: t for t in tests + RESULT["unlike_phantoms"]}
    share = {p["name"]: 100 * p["estimate_over_truth"]["network"] for p in shares["phantoms"]}
    water, insert, short = s3["water_cylinder"], s3["insert_phantom"], s3["shortcut"]
    loss = {place: insert["hu_without_scatter"][place] - insert["hu_with_scatter"][place] for place in ("bone", "water in the centre")}
    one_energy = s1["one_energy"].values()
    attenuation = max([abs(m["error_percent"]) for m in one_energy] + [abs(s1["spectrum"]["water_error_percent_corrected"])])
    energies = [r["energy_kev"] for r in s2["rows"]]

    # statements without a number of their own
    assert min(GAIN["each_phantom"]) > 0  # "on all 10 phantoms"
    assert max(METHODS, key=lambda m: METHODS[m]["cnr_percent"]["mean"]) == "none"  # "no correction improves the CNR"
    for name in ("unlike_skull", "unlike_chest"):  # "all 5 networks are worse than the kernel"
        mean = by_name[name]["mean"]
        assert min(mean["network"]["rms_hu_of_each_network"]) > mean["kernel"]["rms_hu"]
    assert [t["name"] for t in lost] == ["extra03"] and lost[0]["rods"].count("bone") == 3  # "three thick bone rods"
    assert lost[0]["mean"]["constant"]["rms_hu"] < lost[0]["mean"]["network"]["rms_hu"]  # "loses to the constant"
    assert len({len(t["runs"]) for t in tests}) == 1 and {len(t["runs"]) for t in RESULT["unlike_phantoms"]} == {1}
    assert len({r["photons"] for r in s2["rows"]}) == 1

    s4_wins = sum(t["errors"]["kernel"]["rms_hu"] < t["errors"]["constant"]["rms_hu"] for t in s4["test_phantoms"])
    return dict(
        kvp=f"{c.KVP:.0f}", sad=f"{c.SAD_MM / 10:.0f}", sdd=f"{c.SDD_MM / 10:.0f}", det_u=f"{c.DET_U_MM / 10:.0f}",
        det_v=f"{c.DET_V_MM / 10:.0f}", views=c.N_PROJ, mas=f"{s5['noise']['scan_mas']:.0f}",
        gate=s2["versions"]["opengate"].split(".")[0], cap=f"{100 * corrections.LARGEST_SCATTER_FRACTION:.0f}",
        widest=f"{c.field_of_view_radius_mm() / 5:.1f}",
        angles=short["angles"], denser=short["denser_angles"], pixel=f"{s3['settings']['scatter_pixel_mm'] / 10:.0f}",
        million=f"{short['photons'] / short['angles'] / 1e6:.0f}", beam_million=f"{s2['rows'][0]['photons'] / 1e6:.0f}",
        d_low=f"{min(diameters):.0f}", d_high=f"{max(diameters):.0f}", rods_low=min(rods), rods_high=max(rods),
        train=len(groups["train"]), validation=len(groups["validation"]), n4=len(s4["test_phantoms"]),
        n5=len(s5["test_phantoms"]), n=len(tests), scans=len(tests[0]["runs"]), n_unlike=len(unlike),
        lost=len(lost), lost_unlike=sum(t["network_fails"] for t in RESULT["unlike_phantoms"]),
        constant=f"{100 * s4['settings']['constant']['level_of_open_beam']:.2f}",
        strength=f"{s4['settings']['kernel']['factor']:.3f}", width=s4["settings"]["kernel"]["width_mm"],
        weights=f"{s5['network']['parameters']:,}", networks=len(s5["network"]["training"]),
        attenuation=rounded_up(attenuation, 2), materials={4: "four"}[len(one_energy)],
        limit_water=f"{s1['one_energy']['water']['limit_percent']:.0f}", limit_rods=f"{s1['one_energy']['bone']['limit_percent']:.0f}",
        nist=rounded_up(s2["largest_difference_percent"], 1), e_low=min(energies), e_high=max(energies),
        limit_nist=re.search(r"30 to 150 keV \| Within (\d+)%", (ROOT / "docs" / "plan.md").read_text())[1],
        change=f"{short['rms_change_hu']['scatter_removed']:.1f}", limit=f"{short['limit_hu']:.0f}",
        voxel=f"{short['local_change_hu']['scatter_removed']['largest_voxel']:.0f}",
        cylinder=f"{phantoms.water_cylinder().body.radius / 5:.0f}", fraction=f"{100 * water['scatter_fraction_centre']:.0f}",
        centre=f"{-water['centre_hu']['with_scatter']:.0f}", water_loss=5 * round(loss["water in the centre"] / 5),
        bone_loss=f"{loss['bone']:.0f}",
        rms={m: f"{METHODS[m]['rms_hu']['mean']:.0f}" for m in METHODS},
        rms4={m: f"{v['rms_hu_mean_of_phantoms']:.0f}" for m, v in s4["summary"].items()}, wins4=s4_wins,
        rms5={m: f"{v['rms_hu_mean_of_phantoms']:.0f}" for m, v in s5["summary"].items()},
        noisy5={m: f"{v['rms_hu_with_quantum_noise']:.0f}" for m, v in s5["summary"].items()},
        gain5="{:.1f} HU (95% interval {:.1f} to {:.1f})".format(
            s5["differences"]["kernel_minus_network"]["mean_hu"], *s5["differences"]["kernel_minus_network"]["interval_95_hu"]),
        gain=f"{GAIN['mean']:.1f}", low=f"{GAIN['interval_95'][0]:.1f}", high=f"{GAIN['interval_95'][1]:.1f}",
        chest=f"{share['unlike_chest']:.0f}", skull=f"{share['unlike_skull']:.0f}",
        w_small=f"{unlike['small'].body.radius / 5:.0f}", w_large=f"{unlike['large'].body.radius / 5:.0f}",
        shift=f"{unlike['shifted'].body.x / 10:.0f}", w_lung=f"{unlike['chest'].inserts[0].radius / 5:.1f}",
        repeated=f"{saved('stage7/repeat_check.json')['numbers_compared']:,}",
    )


def note_statements(f):
    year, month, day = re.search(r"date-released: (\d+)-(\d+)-(\d+)", (ROOT / "CITATION.cff").read_text()).groups()
    assert month == "12"
    rms = f["rms"]
    return [
        f"{day} December {year}",
        f"In {f['n']} simulated test phantoms, scatter causes a root-mean-square (RMS) error of {rms['none']}~HU",
        f"Subtracting a constant leaves {rms['constant']}~HU, a kernel method {rms['kernel']}~HU and a small neural network {rms['network']}~HU.",
        f"on {f['n_unlike']} phantoms that look different from the training set, the network lost to a simpler method {f['lost_unlike']} times.",
        f"{f['kvp']}~kVp spectrum",
        f"{f['sad']}~cm from source to axis, {f['sdd']}~cm to an ideal ${f['det_u']}\\times{f['det_v']}$~cm detector, {f['views']} projections over a full turn.",
        f"GATE~{f['gate']}",
        f"{f['angles']} angles with {f['million']}~million photons each on {f['pixel']}~cm pixels",
        f"thorax protocol with {f['mas']}~mAs",
        f"Water cylinders, {f['d_low']} to {f['d_high']}~cm wide, with {f['rods_low']} to {f['rods_high']} rods of bone, fat or lung: "
        f"{f['train']} for training, {f['validation']} for validation, {f['n']} for testing.",
        f"never more than {f['cap']}\\% of the signal",
        f"{f['constant']}\\% of the open beam everywhere",
        f"${f['strength']}\\,G*[-I\\ln I]$",
        f"standard deviation of {f['width']}~mm",
        f"{f['weights']} weights",
        f"All network results are the mean of {f['networks']} trained networks.",
        f"within {f['attenuation']}\\% of the input attenuation",
        f"GEANT4 agrees with NIST attenuation in water within {f['nist']}\\% from {f['e_low']} to {f['e_high']}~keV.",
        f"Using {f['angles']} instead of {f['denser']} angles changes the image by {f['change']}~HU (RMS); "
        f"the limit was {f['limit']}~HU, and single voxels change by up to {f['voxel']}~HU.",
        f"Network images: first of {f['networks']} networks. Numbers: mean of all {f['networks']}.",
        f"In a plain water cylinder of {f['cylinder']}~cm, {f['fraction']}\\% of the signal behind the middle is scatter",
        f"The centre then reads {f['centre']}~HU too low.",
        f"Mean of {f['n']} phantoms with {f['scans']} scans each",
        f"{f['n']} test phantoms from the training recipe",
        f"on all {f['n']} phantoms. The mean gain is {f['gain']}~HU (95\\% interval {f['low']} to {f['high']}, from {f['n']} phantoms).",
        f"for {f['n_unlike']} phantoms unlike the training set, one scan each",
        f"On the skull and chest phantoms, all {f['networks']} networks are worse than the kernel.",
        f"the network finds {f['chest']}\\% of the true scatter in the chest and {f['skull']}\\% in the skull",
        f"On {'one' if f['lost'] == 1 else f['lost']} of the {f['n']} test phantoms, with three thick bone rods, it also loses narrowly to the constant.",
    ]


def readme_statements(f):
    """All statements with a result or a scan setting."""
    assert "vmin=-100, vmax=100" in (ROOT / "scripts" / "stage6_comparison.py").read_text()  # colours of the Stage 6 maps
    of_networks = f"the first of {f['networks']} networks"
    return [
        f"The network images show {of_networks}; the numbers are the mean of all {f['networks']}.",
        f"RMS error on {f['n']} test phantoms |",
        f"by {f['gain']} HU on average (95% interval {f['low']} to {f['high']}), on all {f['n']} phantoms",
        f"It lost to a simpler method on {f['lost_unlike']} of {f['n_unlike']}: skull, chest and, narrowly, a large phantom.",
        f"X-ray spectrum, {f['kvp']} kVp", f"GEANT4 through GATE {f['gate']}<br/>", f"GATE {f['gate']}, RTK, SpekPy and PyTorch pass",
        f"within {f['attenuation']}% of the input for all {f['materials']} materials (limits: {f['limit_water']}% and {f['limit_rods']}%)",
        f"Within {f['nist']}% of NIST from {f['e_low']} to {f['e_high']} keV (limit: {f['limit_nist']}%)",
        f"Behind the middle of a {f['cylinder']} cm water cylinder {f['fraction']}% of the signal is scatter, and the centre reads {f['centre']} HU too low.",
        f"Simulating {f['angles']} angles passes the test: the root-mean-square (RMS) image change is {f['change']} HU (limit: {f['limit']}). "
        f"Single voxels change by up to {f['voxel']} HU",
        f"On {f['n4']} unseen phantoms the RMS error falls from {f['rms4']['none']} HU to {f['rms4']['constant']} HU with a constant "
        f"and {f['rms4']['kernel']} HU with a kernel. The kernel is better on {f['wins4']} of {f['n4']} phantoms",
        f"On {f['n5']} unseen phantoms the RMS error, without the quantum noise in the image, is {f['rms5']['network']} HU with the network "
        f"and {f['rms5']['kernel']} HU with the kernel. Mean gain {f['gain5']}.",
        f"On {f['n']} test phantoms the network is best: its RMS error is {f['gain']} HU lower than that of the kernel (95% interval {f['low']} to {f['high']}).",
        f"On {f['n_unlike']} phantoms unlike the training set, the network fails on {f['lost_unlike']}: large, skull and chest",
        f"All {f['repeated']} saved numbers are identical.",
        f"{f['beam_million']} million photons per energy",
        f"lowers water in the centre by about {f['water_loss']} HU and bone by {f['bone_loss']} HU. "
        f"With only {f['angles']} simulated angles, the RMS image change stays below the {f['limit']} HU limit.",
        f"errors of the {f['n5']} test phantoms and gain", f"RMS error of the {f['n5']} test phantoms, gain over the kernel",
        f"the RMS error is {f['noisy5']['network']} HU for the first network and {f['noisy5']['kernel']} HU for the kernel",
        f"error maps of {f['n_unlike']} unlike phantoms, and three measures for {f['n']} test phantoms",
        f"HU error in {f['n_unlike']} phantoms unlike the training set, without quantum noise. The colours end at ±100 HU.",
        f"The network maps show {of_networks}; the RMS values are the mean of all {f['networks']}.",
        f"{f['n']} test phantoms from the training recipe (points: mean of {f['scans']} scans; black: mean and 95% interval), "
        f"and the RMS error of the {f['n_unlike']} unlike phantoms",
        f"objects up to {f['widest']} cm wide",
        f"fails narrowly on {'one' if f['lost'] == 1 else f['lost']} phantom in {f['n']}",
    ]


def note_rows(f):
    """All table rows of the note, complete."""
    rows = []
    for method, name in (("none", "No correction"), ("constant", "Constant"), ("kernel", "Kernel"), ("network", "Network")):
        m = METHODS[method]
        values = (m["rms_hu"]["mean"], m["largest_voxel_hu"], m["uneven_hu"]["mean"], m["cnr_percent"]["mean"],
                  m["rms_hu_with_quantum_noise"]["mean"])
        rows.append(" & ".join([name, *(f"{v:.0f}" for v in values)]) + r" \\")
    different = dict(small=f"{f['w_small']} cm wide", shifted=f"{f['shift']} cm off centre", large=f"{f['w_large']} cm wide",
                     skull="ring of bone", chest=f"two lungs, {f['w_lung']} cm wide")
    for item in RESULT["unlike_phantoms"]:
        name = item["name"].removeprefix("unlike_")
        errors = [item["mean"][m]["rms_hu"] for m in ("none", "constant", "kernel", "network")]
        cells = [rf"\textbf{{{e:.0f}}}" if e == min(errors) else f"{e:.0f}" for e in errors]  # bold: best
        rows.append(" & ".join([name.capitalize(), different[name], *cells]) + r" \\")
    return rows


def readme_rows():
    """All rows of the main table of the README, complete, and the first two cells of the stage table."""
    rows = []
    for method, name in (("none", "No correction"), ("constant", "Constant subtraction"), ("kernel", "Kernel"), ("network", "**Small neural network**")):
        m = METHODS[method]
        rms = f"{m['rms_hu']['mean']:.0f} HU"
        rows.append(f"| {name} | {f'**{rms}**' if method == 'network' else rms} | {m['largest_voxel_hu']:.0f} HU | "
                    f"{m['rms_hu_with_quantum_noise']['mean']:.0f} HU |")
    questions = ("Do the tools work?", "Is the reconstruction right without scatter?", "Does GEANT4 remove the right number of photons in water?",
                 "How strong is the scatter, and what does it do to the image?", "How well do simple corrections work?",
                 "Does a small neural network do better?", "Which method is best on unseen phantoms, and where does it fail?",
                 "Does a fresh install repeat the main table?")
    return rows + [f"| {stage} | {question} |" for stage, question in enumerate(questions)]


INSTALL_FACTS = [  # not results; the two versions are compared with requirements.txt below
    "You need Python 3.13. This light install takes about 2 GB.", "python3.13 -m venv", "corrects one phantom, about 1 minute",
    "pip install torch==2.16.0", "macOS 15 or later", "2-page summary", "2-page technical note",
]


def left_over(text, statements, names):
    """Pieces of text that still hold a number after all tested statements and all names are removed."""
    text = " ".join(text.split())
    for statement in sorted(statements, key=len, reverse=True):
        assert statement in text, f"not in the text: {statement}"
        text = text.replace(statement, " ")
    for pattern in names:
        text = re.sub(pattern, " ", text)
    return [text[max(0, m.start() - 40):m.end() + 20] for m in re.finditer(r"\d+(?:[.,]\d+)*", text)]


def unchecked_in_note(text):
    body = text.split(r"\begin{document}")[1].split(r"\section*{References")[0]
    names = [r"\\vspace\{3pt\}", r"\\includegraphics\[width=0\.9\\textwidth\]", r"\(Table [12]\)", r"\bGEANT4\b"]
    return left_over(body, note_statements(facts()) + note_rows(facts()), names)


def unchecked_in_readme(text):
    names = [r"\]\([^) ]*\)", r"\bStages? [0-7]( and [0-7])?\b", r"\b(GEANT4|G4|R1)\b", r"#[0-9A-F]{6}\b",  # links, stages, diagram
             r"\bNomura 2019\b", rf"\bGATE {facts()['gate']}\b"]
    return left_over(text, readme_statements(facts()) + readme_rows() + INSTALL_FACTS, names)


def test_every_number_of_the_note():
    assert unchecked_in_note(NOTE) == []


def test_every_number_of_the_readme():
    assert unchecked_in_readme(README) == []
    needed = (ROOT / "requirements.txt").read_text()
    assert "torch==2.16.0" in needed and "Use Python 3.13." in needed


def test_an_unchecked_number_is_found():
    row = r"Kernel & 23 & 221 & 18 & 76 & 33 \\"
    for text in (row + r" Average & 77 & 77 & 77 & 77 & 77 \\", row + r" Kernel & 24 & 221 & 18 & 76 & 33 \\"):
        assert row in NOTE and len(unchecked_in_note(NOTE.replace(row, text))) == 5
    row = "| Kernel | 23 HU | 221 HU | 33 HU |"
    assert row in README and len(unchecked_in_readme(README.replace(row, f"{row}\n| Kernel | 99 HU | 99 HU | 99 HU |"))) == 3
    for heading in ("## Why this project", "## Quick start", "## Credit", "## Author and licence"):
        assert len(unchecked_in_readme(README.replace(heading, f"The error is 99 HU.\n\n{heading}"))) == 1
    assert len(unchecked_in_readme(README + "\n| 5 | 7 |\n")) == 2


def test_links_lead_to_files():
    for page in [ROOT / "README.md", ROOT / "PROGRESS.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
            if not link.startswith(("http", "#")):
                assert (page.parent / link.split("#")[0]).exists(), f"{page.name}: {link}"


def test_repeat_check_finds_a_difference():
    import copy

    import stage7_check_repeat as s7

    assert s7.compare(RESULT, RESULT)["largest_difference"] == 0
    changed = copy.deepcopy(RESULT)
    changed["summary"]["methods"]["network"]["rms_hu"]["mean"] += 1.0
    found = s7.compare(RESULT, changed)
    assert abs(found["largest_difference"] - 1.0) < 1e-9 and not found["main_table_repeated"]
