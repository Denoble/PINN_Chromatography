**Table 2. PINNs on real measured chromatograms** (Tröger's base enantiomers on Chiralpak AD, Mihlbachler et al. 2002). Each model learns from three measured runs and predicts the paper's held-out run; mean ± SD over 5 seeds (classical baseline: one deterministic fit). Isotherm: learned q*(c) against the independently measured isotherm points (relative L2). Spread (median over seeds): departure of the predicted q* from a single curve of c (0 = a true isotherm). N = uL/(2D), median over seeds. Last column: whether the independent exploration runs (`2_real_data_exploration/`, 1–2 seeds, different code) give the same held-out error. Paper (PANACHE): 0.03 (OE3), 0.08 (OE7).

| Model | Held-out OE3 | Held-out OE7 | Isotherm vs measured (enant. 1 / 2) | Spread (1 / 2) | Plates N (1 / 2) | Independent exploration |
|---|---|---|---|---|---|---|
| Classical: ED model with the measured isotherm, D fitted (no network) | 0.313 | 0.284 | (uses it) | 0.00 / 0.00 | 608 / 271 | – |
| B1: same network, no physics | 0.030 ± 0.018 | 0.091 ± 0.017 | 1.164 ± 0.410 / 0.997 ± 0.088 | 1.29 / 4.47 | 92 / 92 | OE3: differs (ours lower); OE7: differs (ours lower) |
| M1: free q* (PANACHE), published D | 0.027 ± 0.007 | 0.075 ± 0.017 | 0.173 ± 0.101 / 0.284 ± 0.328 | 0.76 / 1.06 | 92 / 92 | OE3: differs (ours lower); OE7: ✔ same |
| M1: free q*, D fitted | 0.022 ± 0.005 | 0.066 ± 0.007 | 0.077 ± 0.005 / 0.249 ± 0.293 | 0.18 / 0.54 | 87,934 / 7,572 | – |
| Langmuir PINN, D fitted | 0.036 ± 0.003 | 0.264 ± 0.016 | 0.063 ± 0.008 / 0.075 ± 0.001 | 0.00 / 0.00 | 434 / 252 | OE3: differs (ours lower); OE7: ✔ same |
| Monotone-isotherm PINN, published D | 0.300 ± 0.010 | 0.324 ± 0.003 | 0.077 ± 0.005 / 0.060 ± 0.001 | 0.00 / 0.00 | 92 / 92 | OE7: ✔ same |
| Monotone-isotherm PINN, D fitted | 0.040 ± 0.012 | 0.064 ± 0.040 | 0.061 ± 0.001 / 0.059 ± 0.002 | 0.00 / 0.00 | 433 / 295 | OE3: differs (ours lower); OE7: ✔ same |
| M3: q* = c·f(c), published D | 0.299 ± 0.008 | 0.321 ± 0.002 | 0.078 ± 0.005 / 0.060 ± 0.001 | 0.00 / 0.00 | 92 / 92 | – |
| **M3: q* = c·f(c), D fitted** | 0.033 ± 0.004 | 0.055 ± 0.025 | 0.062 ± 0.001 / 0.059 ± 0.001 | 0.00 / 0.00 | 423 / 295 | – |
