// Builds outputs/PINN_Langmuir_Chromatography_Critical_Minerals.pptx from the result CSVs and figures.
// usage: node build_deck_langmuir.js   (needs pptxgenjs; set NODE_PATH to its node_modules if not installed here)
// Every performance number is read from results/*.csv, which compare models with MEASURED (digitised) curves.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const ROOT = path.resolve(HERE, "..");
const RES = path.join(HERE, "results");
const FIG = path.join(HERE, "figures");
const OUT = path.join(ROOT, "outputs", "PINN_Langmuir_Chromatography_Critical_Minerals.pptx");
const SKILL = process.env.PPTX_SKILL_DIR;

// ---------- data ----------
function readCsv(f) {
  const lines = fs.readFileSync(f, "utf8").trim().split(/\r?\n/);
  const split = (l) => { const out = []; let cur = "", q = false;
    for (let i = 0; i < l.length; i++) {
      const ch = l[i];
      if (ch === '"' && q && l[i + 1] === '"') { cur += '"'; i++; }      // escaped quote inside a quoted field
      else if (ch === '"') q = !q;
      else if (ch === "," && !q) { out.push(cur); cur = ""; }
      else cur += ch;
    }
    out.push(cur); return out; };
  const head = split(lines[0]);
  return lines.slice(1).map((l) => Object.fromEntries(split(l).map((v, i) => [head[i], v])));
}
const VM = readCsv(path.join(RES, "variants_vs_measured.csv"));
const IC = readCsv(path.join(RES, "interior_check.csv"));
const get = (c, m, d, s, run) => VM.find((r) => r.case === c && r.model === m && r.D_ax === d && r.seed === String(s) && r.run === run);
const L2 = (c, m, d, s) => { const r = VM.find((x) => x.case === c && x.model === m && x.D_ax === d && x.seed === String(s) && x.role === "held out"); return r ? r.rel_L2 : "n/a"; };
const P = (r) => JSON.parse(r.fitted_params);
const fmt = (x, n = 2) => Number(x).toFixed(n);
const curves = (c) => { const rows = readCsv(path.join(RES, `deck_curves_${c}.csv`)); return { cols: Object.keys(rows[0]), rows }; };
function pngSize(f) { const b = fs.readFileSync(f); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

const lang7 = P(get("oe7", "langmuir", "fitted", 1234, "OE7"));
const lang3 = P(get("oe3", "langmuir", "fitted", 1234, "OE3"));
const mono7 = P(get("oe7", "mono", "fitted", 1234, "OE7"));
const mono3 = P(get("oe3", "mono", "fitted", 1234, "OE3"));
const spreadFree = IC.filter((r) => r.model === "free").map((r) => r.q_spread_at_same_c);
const spreadFloor = IC.find((r) => r.model === "mono").q_spread_at_same_c;
const minInterior = Math.min(...IC.map((r) => Number(r.min_c_g_per_L)));

// ---------- theme ----------
const THEME = {
  name: "Mineral Graphite",
  headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "1F2A36", lt1: "FFFFFF", dk2: "33475B", lt2: "EEF1F4",
            accent1: "C8692B", accent2: "2A9D8F", accent3: "2A78D6", accent4: "EB6834", accent5: "1BAF7A", accent6: "8A8A8A",
            hlink: "2A78D6", folHlink: "6B4FA0" },
};
const HEX = { ink: "1F2A36", muted: "5B6B7A", grid: "E3E7EB", panel: "EEF1F4", copper: "C8692B", teal: "2A9D8F",
              free: "2A78D6", data: "8A8A8A", lang: "EB6834", mono: "1BAF7A", meas: "1F2A36" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "PINNs for Langmuir chromatography of critical minerals";
pres.author = "CISC889 PINN team";
const C = pres.SchemeColor;
const FOOT = "CISC889 · PINN in critical-minerals chromatography · scores are against measured (digitised) curves";

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 42, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.6, fontSize: 20, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK", background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.6, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.2, fontSize: 20, color: C.accent1, valign: "top" }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.background2 },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK", background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.5, w: 11.7, h: 1.1, fontSize: 40, bold: true, color: C.background1, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 1.9, w: 11.7, h: 4.8, fontSize: 20, color: C.background1, valign: "top" }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.background2 },
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  margin: [0.5, 0.5, 0.7, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 30, bold: true, color: C.text1, valign: "middle" }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 6.98, w: 10.5, h: 0.3, fontSize: 10, color: C.text2 } } },
  ],
  slideNumber: { x: 12.3, y: 6.98, w: 0.6, h: 0.3, fontSize: 10, color: C.text2 },
});

const S = (sec) => pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
const tx = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontSize: 14, color: C.text1, valign: "top", margin: 0.05 }, o));
function card(slide, x, y, w, h, head, body, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || C.background2 }, line: { color: opts.fill || C.background2 }, objectName: "card " + head });
  tx(slide, head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.45, fontSize: 17, bold: true, color: opts.headColor || C.text1 });
  tx(slide, body, { x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.75, fontSize: opts.size || 14 });
}
function circleNum(slide, x, y, n, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { color }, objectName: "step " + n });
  tx(slide, String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
}
function image(slide, file, x, y, maxW, maxH, alt) {
  const s = pngSize(path.join(FIG, file)); let w = maxW, h = maxW * s.h / s.w;
  if (h > maxH) { h = maxH; w = maxH * s.w / s.h; }
  slide.addImage({ path: path.join(FIG, file), x: x + (maxW - w) / 2, y, w, h, altText: alt });
}
const axis = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
               catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
               catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" } };
const table = (rows, o) => Object.assign({ fontSize: 12, color: HEX.ink, border: { type: "solid", pt: 0.75, color: "D5DBE1" }, valign: "middle", margin: 0.06, autoPage: false }, o);
const hdr = (cells) => cells.map((t) => ({ text: t, options: { bold: true, fill: { color: HEX.panel } } }));

// ---------- 1. title ----------
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
s.addText("PINNs for Langmuir chromatography of critical minerals", { placeholder: "title" });
s.addText([
  { text: "Background, status of open problems 1-6, and how PINNs can help maximise separation", options: { breakLine: true } },
  { text: "CISC889 team project · 5 December 2026", options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("Evidence tier for every model result in this deck: analogue (Tröger's base enantiomers, not metals). Measured curves are digitised from Mihlbachler et al. 2002 by the PANACHE authors. No metal-column measurement is in the project folder yet.");

// ---------- 2. measured first ----------
s = S("Opening");
s.addText("Measured data first: every model against held-out run OE7", { placeholder: "title" });
{
  const cv = curves("oe7"); const rows = cv.rows.filter((r) => Number(r.t_min) >= 11 && Number(r.t_min) <= 21.5);
  const series = [{ name: "t (min)", values: rows.map((r) => Number(r.t_min)) }].concat(cv.cols.slice(1).map((n) => ({ name: n, values: rows.map((r) => Number(r[n])) })));
  s.addChart(pres.charts.SCATTER, series, Object.assign({}, axis, {
    x: 0.6, y: 1.45, w: 8.0, h: 5.3, chartColors: [HEX.meas, HEX.free, HEX.data, HEX.lang, HEX.mono], lineSize: 2, lineDataSymbol: "none",
    showLegend: true, legendPos: "b", legendFontSize: 11, showTitle: true, title: "OE7 outlet concentration (g/L) against time (min)", titleFontSize: 13, titleColor: HEX.ink,
    valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", catAxisMinVal: 11, catAxisMaxVal: 21.5, catAxisMajorUnit: 1, catAxisLabelFormatCode: "0", objectName: "OE7 chart",
  }));
  const items = [
    ["PANACHE (free q*)", `${L2("oe7", "free", "fixed", 1234)} / ${L2("oe7", "free", "fixed", 2025)}`, HEX.free],
    ["Monotone isotherm + fitted D", `${L2("oe7", "mono", "fitted", 1234)}`, HEX.mono],
    ["Data-only network", `${L2("oe7", "data", "fixed", 1234)} / ${L2("oe7", "data", "fixed", 2025)}`, HEX.data],
    ["Langmuir + fitted D", `${L2("oe7", "langmuir", "fitted", 1234)} / ${L2("oe7", "langmuir", "fitted", 2025)}`, HEX.lang],
  ];
  tx(s, "Relative L2 on OE7 (seed 1234 / 2025)", { x: 8.95, y: 1.5, w: 3.8, h: 0.4, fontSize: 15, bold: true });
  items.forEach(([n, v, col], i) => {
    const y = 2.0 + i * 1.02;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.95, y, w: 3.8, h: 0.88, rectRadius: 0.08, fill: { color: HEX.panel }, line: { color: HEX.panel }, objectName: "score " + n });
    s.addShape(pres.shapes.OVAL, { x: 9.1, y: y + 0.32, w: 0.24, h: 0.24, fill: { color: col }, line: { color: col } });
    tx(s, n, { x: 9.45, y: y + 0.08, w: 3.2, h: 0.35, fontSize: 13, color: C.text2 });
    tx(s, v, { x: 9.45, y: y + 0.38, w: 3.2, h: 0.45, fontSize: 20, bold: true });
  });
  tx(s, "Tröger's base enantiomer 2, digitised; not metals. OE7 was never used for training or stopping.", { x: 8.95, y: 6.12, w: 3.8, h: 0.7, fontSize: 11, color: C.text2 });
}
s.addNotes("Source: panache_analysis/results/variants_vs_measured.csv and deck_curves_oe7.csv. Training runs OE5, OE6, OE8; held out OE7. All models share the PANACHE network (5 x 50, tanh, L-BFGS-B). The Langmuir and monotone-isotherm models compute q* from c through the isotherm; the free model outputs q* separately. Lower L2 is better. Seeds: 1234 and 2025 only.");

// ---------- 3. summary ----------
s = S("Opening");
s.addText("Summary", { placeholder: "title" });
card(s, 0.6, 1.5, 5.95, 2.5, "Focus",
  "Equilibrium-dispersive, Langmuir chromatography. We optimise purity, yield and productivity; the plate count is one lever, acting through the apparent dispersion D_app.", { size: 17 });
card(s, 6.75, 1.5, 5.95, 2.5, "The physics term helps",
  `On both held-out measured runs, PINNs beat a data-only network: OE7 ${L2("oe7", "free", "fixed", 2025)}-${L2("oe7", "free", "fixed", 1234)} against ${L2("oe7", "data", "fixed", 1234)}-${L2("oe7", "data", "fixed", 2025)}; OE3 ${L2("oe3", "free", "fixed", 1234)} against ${L2("oe3", "data", "fixed", 1234)}.`, { size: 17 });
card(s, 0.6, 4.2, 5.95, 2.5, "Langmuir, tested against measurement",
  `Enantiomer 1: a Langmuir PINN predicts held-out OE3 to L2 ${L2("oe3", "langmuir", "fitted", 1234)}. Enantiomer 2: the fit pins b at 0, a linear isotherm, and misses OE7 (L2 ${L2("oe7", "langmuir", "fitted", 1234)}).`, { size: 17 });
card(s, 6.75, 4.2, 5.95, 2.5, "Interior fixed, at a price",
  `With an isotherm built in, q* is one function of c (spread ${spreadFloor}, the binning floor) instead of ${spreadFree.join(" and ")}. The apparent plate count then depends on the isotherm assumed: about ${fmt(lang7.N_apparent, 0)}-${fmt(mono7.N_apparent, 0)}, not 92.`, { size: 17 });
s.addNotes("All results: tier analogue, team results (`ours`), confidence 0.4 until a team member reruns them. One or two seeds per model.");

// ---------- background ----------
pres.addSection({ title: "Background" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Background" });
s.addText("Background", { placeholder: "title" });
s.addText("Langmuir and non-Langmuir chromatography, and where plate count fits", { placeholder: "body" });

s = S("Background");
s.addText("Equilibrium and Langmuir answer two different questions", { placeholder: "title" });
card(s, 0.6, 1.5, 5.6, 3.6, "Kinetics: is the column 'equilibrium'?",
  [{ text: "Equilibrium-dispersive (ED) model: fluid and solid are in local equilibrium.", options: { bullet: true, breakLine: true } },
   { text: "Finite mass-transfer rate is lumped into one apparent dispersion coefficient D_app.", options: { bullet: true, breakLine: true } },
   { text: "D_app sets the band broadening, and so the plate count N.", options: { bullet: true } }], { size: 15 });
card(s, 7.1, 1.5, 5.6, 3.6, "Thermodynamics: what is q*(c)?",
  [{ text: "The isotherm: linear, Langmuir, anti-Langmuir, or with an inflection.", options: { bullet: true, breakLine: true } },
   { text: "Sets retention, selectivity and capacity.", options: { bullet: true, breakLine: true } },
   { text: "Under overload it also shapes the band, whatever N is.", options: { bullet: true } }], { size: 15 });
s.addShape(pres.shapes.OVAL, { x: 6.25, y: 2.95, w: 0.8, h: 0.8, fill: { color: HEX.copper }, line: { color: HEX.copper }, objectName: "and" });
tx(s, "+", { x: 6.25, y: 2.95, w: 0.8, h: 0.8, fontSize: 28, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.35, w: 12.1, h: 1.35, rectRadius: 0.08, fill: { color: "FFFFFF" }, line: { color: "D5DBE1", width: 1 }, objectName: "ED equation" });
tx(s, "ED model, one solute:   (1 + F·dq*/dc) ∂c/∂t + v ∂c/∂z = D_app ∂²c/∂z²,   F = (1 − ε)/ε", { x: 0.8, y: 5.45, w: 11.7, h: 0.5, fontSize: 18, bold: true });
tx(s, "The isotherm enters through dq*/dc; the kinetics through D_app. A PINN can fit both from outlet curves (slides 11-12).", { x: 0.8, y: 5.98, w: 11.7, h: 0.6, fontSize: 14, color: C.text2 });
s.addNotes("Katsoulas et al. 2023, J. Chromatogr. A 1708, 464345, p. 1-3: EDM assumes local equilibrium; apparent dispersion = axial dispersion + mass-transfer term; eq. 2.6 and 2.9. Subraveti et al. 2023, Ind. Eng. Chem. Res. 62, 5929, p. 5931: PANACHE uses the ED model; D_ax accounts for axial dispersion and mass-transfer resistance. Neither source is in Zotero yet.");

s = S("Background");
s.addText("Isotherm shapes: Langmuir and the non-Langmuir family", { placeholder: "title" });
{
  const xs = Array.from({ length: 26 }, (_, i) => i * 0.2);
  const ser = [
    { name: "c", values: xs },
    { name: "Linear  q = Hc", values: xs.map((x) => 2 * x) },
    { name: "Langmuir  q = Hc/(1 + bc)", values: xs.map((x) => 2 * x / (1 + 0.35 * x)) },
    { name: "Anti-Langmuir  q = Hc/(1 - bc)", values: xs.map((x) => 2 * x / (1 - 0.1 * x)) },
    { name: "With an inflection (BET-like)", values: xs.map((x) => 1.2 * x * (1 + 0.6 * x) / (1 + 0.2 * x + 0.03 * x * x)) },
  ];
  s.addChart(pres.charts.SCATTER, ser, Object.assign({}, axis, {
    x: 0.6, y: 1.45, w: 6.6, h: 5.3, chartColors: [HEX.data, HEX.lang, HEX.teal, HEX.free], lineSize: 2.25, lineDataSymbol: "none",
    showLegend: true, legendPos: "b", legendFontSize: 11, showTitle: true, title: "Illustrative q*(c), arbitrary units (not data)", titleFontSize: 13, titleColor: HEX.ink,
    catAxisMinVal: 0, catAxisMaxVal: 5, catAxisMajorUnit: 1, showCatAxisTitle: true, catAxisTitle: "c", showValAxisTitle: true, valAxisTitle: "q*", catAxisTitleColor: HEX.muted, valAxisTitleColor: HEX.muted, objectName: "isotherm shapes",
  }));
  tx(s, [
    { text: "Langmuir: ", options: { bold: true } }, { text: "concave; sites saturate at q_max = H/b. The usual first model for ion exchange and extraction chromatography of rare earths.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "Non-Langmuir: ", options: { bold: true } }, { text: "anti-Langmuir (convex), mixed Langmuir/anti-Langmuir, and isotherms with an inflection. Our Tröger's base data are of this kind: the PANACHE authors report an inflection.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "In the ED model ", options: { bold: true } }, { text: "the curvature decides which edge of an overloaded band self-sharpens. That is model behaviour. We do not use it to label or predict measured peaks: each measured peak is described on its own.", options: {} },
  ], { x: 7.55, y: 1.55, w: 5.15, h: 5.2, fontSize: 15 });
}
s.addNotes("Curves are illustrations with arbitrary parameters, not data. Sources: Subraveti et al. 2023, p. 5929 (Tröger's base shows an inflection in the isotherm), p. 5933 (mixed Langmuir M1, generalised Langmuir eq. 8), p. 5934-5935 (simulated: dispersion on the desorption front for Langmuir, on the adsorption front for anti-Langmuir). Max-Hansen et al. 2015, p. 152-153: Langmuir binding with a modifier for rare earths on HDEHP-C18. Project rule: no general relation among retention, asymmetry and peak shape is accepted for real columns.");

s = S("Background");
s.addText("Plate count lives in the dispersion term: N = vL / 2D_app", { placeholder: "title" });
card(s, 0.6, 1.5, 4.6, 5.2, "Where N comes from",
  [{ text: "Linear isotherm, ED model:", options: { breakLine: true } },
   { text: "band speed v/(1 + aF), spreading D_app/(1 + aF)", options: { bullet: true, breakLine: true } },
   { text: "at the outlet, σ² = 2·D_app·L / v", options: { bullet: true, breakLine: true } },
   { text: "H = σ²/L = 2·D_app/v, so N = vL / (2·D_app)", options: { bullet: true, breakLine: true, bold: true } },
   { text: " ", options: { breakLine: true, fontSize: 8 } },
   { text: "Under overload the isotherm also sets the band width, so N alone no longer describes the peak.", options: { breakLine: true } },
   { text: " ", options: { breakLine: true, fontSize: 8 } },
   { text: "Example: released PANACHE values for enantiomer 2 give N ≈ 1.965 × 10 / (2 × 0.1071) ≈ 92.", options: {} }], { size: 14 });
s.addTable([
  hdr(["Lever", "What it changes", "Acts on"]),
  ["Solvent system / modifier", "Retention and selectivity, e.g. H = H0·s^(−ν) with nitric acid on HDEHP", "Thermodynamics"],
  ["Column material", "Capacity q_max (ligand density), particle size, mass transfer", "Both"],
  ["Flow rate", "Plate height through the Knox equation h = B/v + A·v^(1/3) + C·v", "Kinetics (N) and throughput"],
  ["Pressure", "Caps flow rate, column length and particle size together", "A constraint on N per unit time"],
], table(null, { x: 5.45, y: 1.5, w: 7.25, colW: [1.85, 3.85, 1.55], fontSize: 13, rowH: 0.95 }));
tx(s, "Optimising these levers raises N where kinetics limit the separation; where the isotherm limits it, selectivity and load matter more.", { x: 5.45, y: 6.25, w: 7.25, h: 0.5, fontSize: 12, color: C.text2 });
s.addNotes("Derivation from Katsoulas et al. 2023 eq. 2.6 (p. 3). Knox equation and D_AX = h·v/2: Max-Hansen et al. 2015, p. 153; modifier dependence H = H0·s^(−ν): p. 152; flow-rate calibration 1-3 mL/min: p. 157. D_app grows with v² through the mass-transfer term: Katsoulas eq. 2.9, p. 3. N ≈ 92 uses released-code values (v = 1.965 cm/min, L = 10 cm, D = 0.1071 cm²/min, fitted by the original authors).");

s = S("Background");
s.addText("Our focus, and what we optimise", { placeholder: "title" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.5, w: 12.1, h: 1.35, rectRadius: 0.08, fill: { color: HEX.ink }, line: { color: HEX.ink }, objectName: "focus" });
tx(s, "Focus: equilibrium-dispersive, Langmuir chromatography of critical minerals. Choose solvent system, column material, flow rate and pressure to raise efficiency and selectivity.",
  { x: 0.85, y: 1.6, w: 11.6, h: 1.15, fontSize: 18, bold: true, color: C.background1, valign: "middle" });
const stats = [["99 %", "purity, held as a constraint"], ["73-98.5 %", "yield, traded against productivity"], ["0.18-0.45", "kg Tm per m³ column per second"]];
stats.forEach(([v, l], i) => {
  const x = 0.6 + i * 4.1;
  tx(s, v, { x, y: 3.15, w: 3.9, h: 0.95, fontSize: 40, bold: true, color: C.accent1 });
  tx(s, l, { x, y: 4.1, w: 3.9, h: 0.5, fontSize: 14, color: C.text2 });
});
tx(s, [
  { text: "One rare-earth example (heavy REEs on HDEHP-C18, ED model with Langmuir binding): ", options: { bold: true } },
  { text: "the operating point was chosen by optimising load, gradient length, CIP length and flow rate for productivity and yield under a purity constraint, then checked with one experiment. The plate count is a means to that end, not the target.", options: {} },
], { x: 0.6, y: 4.9, w: 12.1, h: 1.2, fontSize: 15 });
tx(s, "Those numbers are from a published model optimisation plus one validation run, not from our work.", { x: 0.6, y: 6.2, w: 12.1, h: 0.4, fontSize: 12, color: C.text2 });
s.addNotes("Max-Hansen et al. 2015, Adv. Mater. Phys. Chem. 5, 151-160 (CC BY): Table 3 and p. 158 (Pareto points, productivity 0.181-0.447 kg/(m3·s), yield 98.5-73.3 % at 99 % purity); decision variables p. 155-156; validation p. 158-159. No overloading experiments were performed to measure capacity (p. 155). Tier: metal-column, but the optimisation itself is simulated.");

// ---------- open problems ----------
pres.addSection({ title: "Open problems 1-6" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Open problems 1-6" });
s.addText("Open problems 1-6", { placeholder: "title" });
s.addText("What we did since 4 December, judged against measured curves", { placeholder: "body" });

s = S("Open problems 1-6");
s.addText("Where each open problem stands", { placeholder: "title" });
s.addTable([
  hdr(["#", "Problem", "What we did", "Status"]),
  ["1", "Interior c splits; q* not single-valued in c", "Added Langmuir and monotone-isotherm PINNs: q* = f(c) by construction", "Fixed by construction; costs outlet accuracy; small negative c remains inside"],
  ["2", "No data-only baseline", "Same network trained on data only", "Done: the physics term helps on OE7 and OE3"],
  ["3", "One seed, one person", "Second seed for each OE7 model (run by Claude, not a teammate)", "Partly: confidence stays 0.4 until a teammate reruns"],
  ["4", "Wiki empty", "6 pages written; Zotero, qmd, Graphiti not reachable", "Partly: literature claims wait under 'Not Verfied'"],
  ["5", "Source disagreements", "All five checked against paper, SI, workbook and code", "Documented; open until the authors confirm"],
  ["6", "No metal-column data", "Literature search; one open ED-Langmuir rare-earth study plus 4 leads", "Open: no metal measurement filed"],
], table(null, { x: 0.6, y: 1.45, w: 12.1, colW: [0.45, 3.0, 4.6, 4.05], fontSize: 13, rowH: 0.72 }));
s.addNotes("Details: wiki/contributions/rajesh/team-pinn-port.md, wiki/questions/panache-source-disagreements.md, wiki/questions/measured-metal-column-data.md, wiki/log.md.");

s = S("Open problems 1-6");
s.addText("Problem 1: the free model's q* is not a function of c", { placeholder: "title" });
image(s, "10_interior_q_vs_c.png", 0.6, 1.45, 12.1, 3.9, "Predicted q* against predicted c inside the column for OE7: free model scattered, isotherm models on one curve");
tx(s, [
  { text: "Spread of q* at equal c (fraction of max q*): ", options: { bold: true } },
  { text: `free model ${spreadFree.join(" and ")} for the two seeds; isotherm-constrained models ${spreadFloor}, which is the floor set by the bin width. `, options: {} },
  { text: "Price: ", options: { bold: true } },
  { text: `with the released D_ax the constrained models miss OE7 badly (L2 ${L2("oe7", "mono", "fixed", 1234)}-${L2("oe7", "langmuir", "fixed", 1234)}); fitting D_ax recovers much of it. Every model still dips below zero somewhere inside (lowest ${fmt(minInterior)} g/L).`, options: {} },
], { x: 0.6, y: 5.45, w: 12.1, h: 1.4, fontSize: 14 });
s.addNotes("Predicted interior fields: no measurement exists inside the column, so these are model outputs only. Source: results/interior_check.csv, figures/10_interior_q_vs_c.png. Spread = mean over 29 c-bins of (95th - 5th percentile of q*) / max q*.");

s = S("Open problems 1-6");
s.addText("Problems 2-3: the physics term helps on both held-out runs", { placeholder: "title" });
{
  const models = [["Data-only", "data", "fixed"], ["PANACHE (free q*)", "free", "fixed"], ["Langmuir + fitted D", "langmuir", "fitted"], ["Monotone + fitted D", "mono", "fitted"]];
  const v = (c) => models.map(([, m, d]) => Number(L2(c, m, d, 1234)));
  s.addChart(pres.charts.BAR, [{ name: "OE7 (enantiomer 2)", labels: models.map((x) => x[0]), values: v("oe7") },
                               { name: "OE3 (enantiomer 1)", labels: models.map((x) => x[0]), values: v("oe3") }],
    Object.assign({}, axis, { x: 0.6, y: 1.45, w: 7.2, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [HEX.copper, HEX.teal],
      valAxisLogScaleBase: 10, valAxisMinVal: 0.01, valAxisMaxVal: 10, showValue: false, showLegend: true, legendPos: "b", legendFontSize: 12, showTitle: true, title: "Relative L2 on the held-out measured run, seed 1234 (log scale; lower is better)",
      titleFontSize: 13, titleColor: HEX.ink, objectName: "held-out error" }));
  s.addTable([
    hdr(["OE7 model", "Seed 1234", "Seed 2025"]),
    ["PANACHE (free q*)", L2("oe7", "free", "fixed", 1234), L2("oe7", "free", "fixed", 2025)],
    ["Data-only", L2("oe7", "data", "fixed", 1234), L2("oe7", "data", "fixed", 2025)],
    ["Langmuir + fitted D", L2("oe7", "langmuir", "fitted", 1234), L2("oe7", "langmuir", "fitted", 2025)],
    ["Monotone, released D", L2("oe7", "mono", "fixed", 1234), L2("oe7", "mono", "fixed", 2025)],
  ], table(null, { x: 8.1, y: 1.6, w: 4.6, colW: [2.2, 1.2, 1.2], fontSize: 13, rowH: 0.5 }));
  tx(s, `OE3, seed 1234: data-only ${L2("oe3", "data", "fixed", 1234)}, PANACHE ${L2("oe3", "free", "fixed", 1234)}, Langmuir ${L2("oe3", "langmuir", "fitted", 1234)}, monotone ${L2("oe3", "mono", "fitted", 1234)}.`, { x: 8.1, y: 4.25, w: 4.6, h: 0.8, fontSize: 14, bold: true });
  tx(s, "Seed spread is small for the physics models and large for the data-only network. A second seed is not a second person: team results stay at confidence 0.4.", { x: 8.1, y: 5.15, w: 4.6, h: 1.6, fontSize: 14, color: C.text2 });
}
s.addNotes("Source: results/variants_vs_measured.csv. The seed-1234 PANACHE run is the 4 December run (Linux); seed 2025 ran on 5 December (Windows, PyTorch 2.15 CPU). Data-only = same 5 x 50 network, data loss only.");

s = S("Open problems 1-6");
s.addText("Testing the Langmuir focus against measurement", { placeholder: "title" });
{
  const row = (lab, c, m, d, run) => { const r = get(c, m, d, 1234, run); return [lab, run, r.rel_L2, `${r.peak_measured} / ${r.peak_model}`, `${r.As10_measured} / ${r.As10_model}`, `${r.max_fall_measured} / ${r.max_fall_model}`]; };
  s.addTable([
    hdr(["Model", "Held-out run", "Rel. L2", "Peak g/L meas. / model", "As (10 %) meas. / model", "Steepest fall g/L/min meas. / model"]),
    row("PANACHE (free q*)", "oe7", "free", "fixed", "OE7"),
    row("Langmuir + fitted D", "oe7", "langmuir", "fitted", "OE7"),
    row("Monotone + fitted D", "oe7", "mono", "fitted", "OE7"),
    row("PANACHE (free q*)", "oe3", "free", "fixed", "OE3"),
    row("Langmuir + fitted D", "oe3", "langmuir", "fitted", "OE3"),
    row("Monotone + fitted D", "oe3", "mono", "fitted", "OE3"),
  ], table(null, { x: 0.6, y: 1.45, w: 12.1, colW: [2.6, 1.4, 1.1, 2.3, 2.2, 2.5], fontSize: 13, rowH: 0.48 }));
  card(s, 0.6, 5.0, 5.95, 1.75, "Enantiomer 2 (OE5-OE8)",
    `Langmuir fit: H = ${fmt(lang7.H)}, b pinned at its bound 0 (linear), D = ${fmt(lang7.D_ax_cm2_min, 4)} cm²/min. A Langmuir ED model does not reproduce these measured runs.`, { size: 13 });
  card(s, 6.75, 5.0, 5.95, 1.75, "Enantiomer 1 (OE1-OE4)",
    `Langmuir fit: H = ${fmt(lang3.H)}, b = ${fmt(lang3.b_L_per_g, 3)} L/g, D = ${fmt(lang3.D_ax_cm2_min, 4)} cm²/min. Close to the free model on OE3; front too steep.`, { size: 13 });
}
s.addNotes("Measured values are digitised (Mihlbachler et al. 2002 via the PANACHE workbook). Fitted parameters are model outputs ('fitted'), one seed for enantiomer 1, two seeds for enantiomer 2 (b at the bound in both). The paper reports that this system's isotherms are not Langmuir (inflection, cooperative adsorption; p. 5929, 5938); the fit result agrees with that report but does not by itself identify the isotherm.");

s = S("Open problems 1-6");
s.addText("Learned isotherms and N depend on the assumption", { placeholder: "title" });
image(s, "11_learned_isotherms.png", 0.6, 1.45, 8.4, 3.2, "Isotherms learned by the Langmuir and monotone PINNs for both enantiomers");
const Ncards = [[`92`, "released D_ax, free q* (enantiomer 2)"], [`${fmt(lang7.N_apparent, 0)}`, "Langmuir PINN, enantiomer 2"], [`${fmt(mono7.N_apparent, 0)}`, "monotone PINN, enantiomer 2"], [`${fmt(lang3.N_apparent, 0)} / ${fmt(mono3.N_apparent, 0)}`, "Langmuir / monotone, enantiomer 1"]];
Ncards.forEach(([v, l], i) => {
  const y = 1.45 + i * 1.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.3, y, w: 3.4, h: 1.15, rectRadius: 0.08, fill: { color: HEX.panel }, line: { color: HEX.panel }, objectName: "N " + l });
  tx(s, "N ≈ " + v, { x: 9.45, y: y + 0.08, w: 3.15, h: 0.55, fontSize: 24, bold: true, color: C.accent1 });
  tx(s, l, { x: 9.45, y: y + 0.62, w: 3.15, h: 0.45, fontSize: 12, color: C.text2 });
});
tx(s, [
  { text: "The isotherm and D_app trade off: ", options: { bold: true } },
  { text: "the same outlet curves give N from 92 to about 300 depending on the isotherm we assume. A PINN can estimate the plate count only together with the isotherm, and outlet data alone may not pin both down (priority gap 4).", options: {} },
], { x: 0.6, y: 4.85, w: 8.4, h: 1.9, fontSize: 15 });
s.addNotes("N = v·L/(2·D_app) with v = 1.965 cm/min and L = 10 cm. These N are model-derived ('fitted'), not measured pulse efficiencies. Learned isotherms are predictions; no measured isotherm is in the folder. The black curve on the left panel is the three-layer model of the original study (SI Table S2), itself a model.");

s = S("Open problems 1-6");
s.addText("Problems 4-5: wiki started, disagreements written down", { placeholder: "title" });
card(s, 0.6, 1.5, 4.6, 5.2, "Wiki pages (6)",
  [{ text: "sources/subraveti2023-panache", options: { bullet: true, breakLine: true } },
   { text: "concepts/equilibrium-dispersive-model-and-plate-count", options: { bullet: true, breakLine: true } },
   { text: "contributions/rajesh/team-pinn-port", options: { bullet: true, breakLine: true } },
   { text: "questions/panache-source-disagreements", options: { bullet: true, breakLine: true } },
   { text: "questions/measured-metal-column-data", options: { bullet: true, breakLine: true } },
   { text: "syntheses/langmuir-focus-and-pinn-role", options: { bullet: true, breakLine: true } },
   { text: " ", options: { breakLine: true, fontSize: 8 } },
   { text: "Zotero, qmd and Graphiti were unreachable, so literature claims sit under 'Not Verfied' with page numbers until the sources get Zotero keys.", options: {} }], { size: 13 });
s.addTable([
  hdr(["Topic", "One source says", "Another says"]),
  ["H2, simulated component 2", "SI Table S1: 2", "Team solver matches the workbook with 1.19"],
  ["Duration t0", "SI Table S1: 800 s", "Workbook ends at 600 s"],
  ["Injection ranges", "SI: τ up to 200 s, c0 up to 5 mg/mL", "Main text and workbook: 20-100 s, 0.3-3.5 mg/mL"],
  ["Extrapolation test runs", "Main text: OE3, OE7, OE11 are interpolation", "SI: OE4, OE8, OE12; Fig. S3 caption says 'experiment 8'"],
  ["Network inputs", "Paper eq. 4: c0 and τ", "Released code: one injection input"],
], table(null, { x: 5.45, y: 1.5, w: 7.25, colW: [1.9, 2.55, 2.8], fontSize: 12, rowH: 0.8 }));
s.addNotes("Checked 2026-12-05 against the main text (p. 5931, 5933, 5939), SI (p. S1, S5-S6), the workbook (601 rows ending at 600 s), dg_one_solute.py lines 74-78 and train_panache_torch.py line 57.");

s = S("Open problems 1-6");
s.addText("Problem 6: still no metal-column measurement", { placeholder: "title" });
s.addTable([
  hdr(["Lead", "What it appears to contain", "Access"]),
  ["Max-Hansen et al. 2015, Adv. Mater. Phys. Chem. 5, 151 (CC BY)", "Heavy REEs on HDEHP-C18, ICP-MS; Dy elution at 7 flow rates; one overloaded validation; ED + Langmuir model", "PDF saved in outputs/leads"],
  ["Ding, Harvey & Wang 2020, Green Chem. 22, 3769", "Two-zone ligand-assisted displacement: Nd, Pr, Dy from magnets", "Library (publisher returned 403)"],
  ["Ling, Purdue PhD dissertation", "Pr and Nd bands overlapped; Langmuir correlation (snippet only)", "Library (repository returned 403)"],
  ["Max-Hansen 2011; Ojala 2012; Knutson 2014 (J. Chromatogr. A)", "Nd-Gd and Eu separations, same group", "Library"],
], table(null, { x: 0.6, y: 1.45, w: 12.1, colW: [4.0, 5.6, 2.5], fontSize: 13, rowH: 0.62 }));
card(s, 0.6, 5.3, 12.1, 1.45, "What closes it",
  "Measured effluent histories for two or more neighbouring rare earths on one column, with L, ID, particle size, porosity, flow, eluent, pH and load. Figures digitised and labelled 'digitised'. Until then every result here is analogue evidence.", { size: 14 });
s.addNotes("wiki/questions/measured-metal-column-data.md. Max-Hansen 2015: calibration injections were in the linear range and no overloading experiments were performed (p. 155); the overloaded Langmuir model rests on one validation run (p. 158-159).");

// ---------- PINN role ----------
pres.addSection({ title: "How PINNs can help" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "How PINNs can help" });
s.addText("How PINNs can help maximise separation", { placeholder: "title" });
s.addText("A proposed workflow, with what is shown and what is still a hypothesis", { placeholder: "body" });

s = S("How PINNs can help");
s.addText("A PINN workflow for choosing operating conditions", { placeholder: "title" });
{
  const steps = [
    ["Measure", "A few overloaded elution curves at 2-4 loads", "shown (analogue)", HEX.teal],
    ["Fit", "Isotherm-constrained PINN learns q*(c) and D_app together", "shown (analogue)", HEX.teal],
    ["Check", "Score shape and L2 on a held-out measured run", "shown (analogue)", HEX.teal],
    ["Optimise", "Search load, flow rate, modifier and column for purity, yield and productivity", "hypothesis", HEX.copper],
    ["Confirm", "Run the chosen point and compare with the prediction", "hypothesis", HEX.copper],
  ];
  const w = 2.25, gap = 0.21;
  steps.forEach(([h, b, tag, col], i) => {
    const x = 0.6 + i * (w + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.7, w, h: 3.6, rectRadius: 0.08, fill: { color: HEX.panel }, line: { color: HEX.panel }, objectName: "step card " + h });
    circleNum(s, x + 0.2, 1.88, i + 1, col);
    tx(s, h, { x: x + 0.8, y: 1.9, w: w - 0.95, h: 0.45, fontSize: 18, bold: true });
    tx(s, b, { x: x + 0.2, y: 2.6, w: w - 0.4, h: 1.9, fontSize: 14 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.2, y: 4.65, w: w - 0.4, h: 0.45, rectRadius: 0.08, fill: { color: col }, line: { color: col }, objectName: "tag " + h });
    tx(s, tag, { x: x + 0.2, y: 4.65, w: w - 0.4, h: 0.45, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  });
  tx(s, [
    { text: "Why a PINN rather than a black box: ", options: { bold: true } },
    { text: "the mass balance lets it extrapolate from few runs (OE3: 0.073 against 1.62 for a data-only network), and the built-in isotherm and D_app separate thermodynamics from efficiency, the two things the levers on slide 7 act on.", options: {} },
  ], { x: 0.6, y: 5.55, w: 12.1, h: 1.2, fontSize: 15 });
}
s.addNotes("Steps 1-3 are shown here on Tröger's base only (analogue tier). Steps 4-5 are untested: no optimisation or confirmation run has been done with a PINN in this project.");

s = S("How PINNs can help");
s.addText("What is shown and what is still a hypothesis", { placeholder: "title" });
card(s, 0.6, 1.5, 5.95, 5.2, "Shown here (analogue, 1-2 seeds)",
  [{ text: `Physics term beats data-only on OE7 and OE3.`, options: { bullet: true, breakLine: true } },
   { text: `An isotherm constraint gives a single-valued q*(c).`, options: { bullet: true, breakLine: true } },
   { text: `A Langmuir PINN predicts OE3 (L2 ${L2("oe3", "langmuir", "fitted", 1234)}) but not OE7 (L2 ${L2("oe7", "langmuir", "fitted", 1234)}).`, options: { bullet: true, breakLine: true } },
   { text: `Fitted D_app, and so N, shifts with the isotherm assumed.`, options: { bullet: true, breakLine: true } },
   { text: `No result here is about metals.`, options: { bullet: true, bold: true } }], { size: 17, headColor: C.accent2 });
card(s, 6.75, 1.5, 5.95, 5.2, "Hypotheses, each with its test",
  [{ text: "H1: a Langmuir PINN calibrated on 3 rare-earth elution curves predicts a 4th to L2 < 0.1. Test: digitised Max-Hansen runs or our own.", options: { bullet: true, breakLine: true } },
   { text: "H2: fitted D_app against flow rate follows a Knox curve. Test: elution at 5 or more flow rates.", options: { bullet: true, breakLine: true } },
   { text: "H3: a PINN-chosen operating point meets the purity target. Test: one confirmation run.", options: { bullet: true, breakLine: true } },
   { text: "H4: D_app and the isotherm are identifiable from outlet curves at several loads and flows. Test: recover known values from simulated data, then compare with a measured isotherm.", options: { bullet: true } }], { size: 16, headColor: C.accent1 });
s.addNotes("Hypotheses are recorded under the project rule: a statement about real behaviour needs a measurement; otherwise it is a hypothesis with the experiment that would test it.");

// ---------- next steps ----------
pres.addSection({ title: "Next steps" });
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Next steps" });
s.addText("Next steps", { placeholder: "title" });
s.addText([
  { text: "A teammate reruns train_variants.py and compare_variants.py (confidence 0.4 to 0.6)", options: { bullet: true, breakLine: true } },
  { text: "Add PANACHE, Katsoulas 2023 and Max-Hansen 2015 to Zotero; move outputs/leads into raw/inbox", options: { bullet: true, breakLine: true } },
  { text: "Get metal-column data: digitise the Max-Hansen Dy flow-rate runs; ask the Wang group for data", options: { bullet: true, breakLine: true } },
  { text: "Add positivity and adaptive loss weights; test D_app versus isotherm identifiability", options: { bullet: true, breakLine: true } },
  { text: "Keep Tröger's base enantiomer 2 as a non-Langmuir negative control", options: { bullet: true } },
], { placeholder: "body", fontSize: 18, paraSpaceAfter: 6 });
s.addNotes("Reproduce: in panache_analysis run train_variants.py for each case/model (see README), train_panache_torch.py oe7 --seed 2025, compare_variants.py, export_deck_curves.py, then node build_deck_langmuir.js.");

(async () => {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  await pres.writeFile({ fileName: OUT });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log(OUT);
})();
