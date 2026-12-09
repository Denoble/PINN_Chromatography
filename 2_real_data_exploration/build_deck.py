"""Build a COPY of the team deck that compares models with experimental data only. Needs python-pptx."""
import csv
from copy import deepcopy
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Pt, Emu

HERE = Path(__file__).resolve().parent
DECK = HERE.parent
p = Presentation(DECK / "PINN_Ligand_Chromatography_Critical_Minerals.pptx")
LEFT, WIDTH, TOP = 812800, 10566400, 1328420
S = list(p.slides)
assert "results pending" in S[11].shapes.title.text and "figures pending" in S[12].shapes.title.text


def set_text(frame, text):
    runs = frame.paragraphs[0].runs
    runs[0].text = text
    for x in runs[1:]:
        x.text = ""


def drop_row(table, row):
    table._tbl.remove(row._tr)


def table_of(s):
    return next(h for h in s.shapes if h.has_table).table


def note(s, text, top=5700000):
    tf = s.shapes.add_textbox(LEFT, top, WIDTH, 700000).text_frame
    tf.word_wrap = True
    tf.text = text
    tf.paragraphs[0].runs[0].font.size = Pt(16)


def figure_slide(heading, fig, text, notes):
    s = p.slides.add_slide(S[11].slide_layout)
    bg = S[11]._element.cSld.bg
    if bg is not None:
        s._element.cSld.insert(0, deepcopy(bg))
    old = s.shapes.title._element
    old.addprevious(deepcopy(S[11].shapes.title._element)); old.getparent().remove(old)
    set_text(s.shapes.title.text_frame, heading)
    w, h = Image.open(HERE / "figures" / fig).size
    wd, ht = WIDTH, int(WIDTH * h / w)
    if ht > 4300000:
        wd, ht = int(4300000 * w / h), 4300000
    s.shapes.add_picture(str(HERE / "figures" / fig), LEFT + (WIDTH - wd) // 2, TOP, Emu(wd), Emu(ht))
    note(s, text)
    s.notes_slide.notes_text_frame.text = notes
    return s


# benchmark slide: experimental case only
t = table_of(S[6])
for row in list(t.rows)[1:]:
    if "simulated" in row.cells[0].text:
        drop_row(t, row)
set_text(S[6].shapes.title.text_frame, "We test against measured curves before metals")
for h in S[6].shapes:
    if h.has_text_frame and "Neither case" in h.text_frame.text:
        set_text(h.text_frame, "The case contains no metals. Its curves are digitised from published figures.")

# results table: experimental rows only
s = S[11]
set_text(s.shapes.title.text_frame, "One of three experimental tests has been run")
t = table_of(s)
for row in list(t.rows)[1:]:
    if not row.cells[0].text.startswith("Experiment"):
        drop_row(t, row)
for row in list(t.rows)[1:]:
    c = list(row.cells)
    if "OE11" in c[0].text:
        set_text(c[0].text_frame, "Experiment OE11 (enantiomer 1 / 2)")
    set_text(c[2].text_frame, "0.087" if "OE7" in c[0].text else "not run")
    set_text(c[3].text_frame, "not run"); set_text(c[4].text_frame, "not run")
box = [h for h in s.shapes if h.has_text_frame][-1]
box.text_frame.word_wrap = True
set_text(box.text_frame, "Relative L2 against the measured outlet curve. One seed.")
s.notes_slide.notes_text_frame.text = "Source: panache_analysis/results/pinn_vs_measured.csv."

curves = figure_slide("All 16 measured elution curves", "00_measured_all.png",
    "Tröger's base, not metals; digitised from published figures. Each run is described by its own measurement.",
    "Digitised from Mihlbachler et al. 2002. Per-run values: panache_analysis/results/measured_shapes.csv.")
fit = figure_slide("PINN against measurement: enantiomer 2", "07_pinn_vs_measured.png",
    "Only OE7 is a test. Outlet data cannot check the interior of the column, where this model's solution is not credible.",
    "Interior c splits and q* is not single-valued in c; do not quote an isotherm from this run.")

# per-run numbers
nums = figure = p.slides.add_slide(S[11].slide_layout)
bg = S[11]._element.cSld.bg
if bg is not None:
    nums._element.cSld.insert(0, deepcopy(bg))
old = nums.shapes.title._element
old.addprevious(deepcopy(S[11].shapes.title._element)); old.getparent().remove(old)
set_text(nums.shapes.title.text_frame, "OE7 peak time matches; peak height is low")
rows = list(csv.reader(open(HERE / "results/pinn_vs_measured.csv")))
head = ["Run", "Role", "Relative L2", "Peak measured (g/L)", "Peak PINN (g/L)", "Peak time measured (min)", "Peak time PINN (min)"]
tb = nums.shapes.add_table(len(rows), 7, LEFT, TOP, WIDTH, 2200000).table
for i, row in enumerate([head] + rows[1:]):
    for j, v in enumerate(row):
        tb.cell(i, j).text = v
        tb.cell(i, j).text_frame.paragraphs[0].runs[0].font.size = Pt(14)
note(nums, "OE7 steepest fall: 2.81 g/L per min measured, 2.08 predicted. The PINN also dips to -0.02 g/L.", top=4200000)

for h in S[14].shapes:
    if not h.has_text_frame:
        continue
    for para in h.text_frame.paragraphs:
        for r in para.runs:
            if "Train the PINN" in r.text or "fill in" in r.text:
                r.text = "Run OE3, OE11, more seeds and baselines against measured curves."
            elif "rate law" in r.text:
                r.text = "Test a rate law against measured breakthrough curves."
            elif "breakthrough" in r.text:
                r.text = "Choose ligand and metals, then measure breakthrough curves."

# keep: intro (1-7), measured curves, comparisons, metals, next steps. Drop simulation-only slides.
ids = p.slides._sldIdLst
el = list(ids)
new = el[len(S):]
order = el[:7] + [new[0], new[1], new[2], el[11], el[13], el[14]]
for e in el:
    ids.remove(e)
    if e not in order:
        p.part.drop_rel(e.rId)
for e in order:
    ids.append(e)
out = DECK / "PINN_Ligand_Chromatography_Critical_Minerals_PANACHE.pptx"
p.save(out)
print(out)
