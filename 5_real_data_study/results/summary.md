# Real-data results (Troeger's base enantiomers, Mihlbachler et al. 2002)

Test = the paper's held-out run (enantiomer 1: OE3; enantiomer 2: OE7), never used in training. Mean ± SD over seeds. Published PANACHE test errors: 0.03 (OE3), 0.08 (OE7).


## Enantiomer 1 (test OE3; paper 0.03; measured peak 5.02 g/L, steepest fall 3.15 g/L/min)

| Model | seeds | Test outlet error | Train outlet error | Isotherm vs measured | Within 10 % | Spread | D (cm²/min) | Plates N | Peak (g/L) | Steepest fall (g/L/min) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ED model, measured isotherm, published D (no network) | 1 | 0.396 | 0.454 | - | - | 0.000 | 0.1071 | 92 | 2.97 | 1.54 | - |
| ED model, measured isotherm, D fitted on training runs (no network) | 1 | 0.313 | 0.276 | - | - | 0.000 | 0.0162 | 608 | 4.53 | 5.78 | - |
| B1 data only (no physics) | 5 | 0.030 ± 0.018 | 0.007 ± 0.000 | 1.164 ± 0.410 | 0.06 ± 0.08 | 20.505 ± 40.835 | 0.1071 ± 0.0000 | 92 ± 0 | 4.95 ± 0.08 | 3.33 ± 0.49 | 18 ± 22 |
| M1 free q* (PANACHE), published D | 5 | 0.027 ± 0.007 | 0.023 ± 0.004 | 0.173 ± 0.101 | 0.56 ± 0.34 | 0.775 ± 0.108 | 0.1071 ± 0.0000 | 92 ± 0 | 4.95 ± 0.04 | 3.17 ± 0.24 | 28 ± 13 |
| M1 free q*, D fitted | 5 | 0.022 ± 0.005 | 0.019 ± 0.007 | 0.077 ± 0.005 | 0.53 ± 0.03 | 0.176 ± 0.013 | 0.0001 ± 0.0001 | 105501 ± 51735 | 4.98 ± 0.03 | 3.15 ± 0.16 | 35 ± 22 |
| Langmuir PINN, D fitted | 5 | 0.036 ± 0.003 | 0.043 ± 0.003 | 0.063 ± 0.008 | 0.66 ± 0.04 | 0.000 ± 0.000 | 0.0227 ± 0.0005 | 432 ± 9 | 5.06 ± 0.01 | 2.87 ± 0.05 | 32 ± 28 |
| Monotone-isotherm PINN, D fitted | 5 | 0.040 ± 0.012 | 0.045 ± 0.011 | 0.061 ± 0.001 | 0.64 ± 0.05 | 0.000 ± 0.000 | 0.0217 ± 0.0026 | 458 ± 63 | 5.07 ± 0.04 | 3.04 ± 0.07 | 74 ± 36 |
| M3 q* = c f(c), published D | 5 | 0.299 ± 0.008 | 0.347 ± 0.003 | 0.078 ± 0.005 | 0.53 ± 0.06 | 0.000 ± 0.000 | 0.1071 ± 0.0000 | 92 ± 0 | 3.69 ± 0.07 | 1.65 ± 0.02 | 28 ± 13 |
| M3 q* = c f(c), D fitted | 5 | 0.033 ± 0.004 | 0.037 ± 0.004 | 0.062 ± 0.001 | 0.62 ± 0.02 | 0.000 ± 0.000 | 0.0229 ± 0.0006 | 429 ± 11 | 5.08 ± 0.02 | 3.09 ± 0.05 | 39 ± 19 |
| Monotone-isotherm PINN, published D | 5 | 0.300 ± 0.010 | 0.345 ± 0.006 | 0.077 ± 0.005 | 0.55 ± 0.02 | 0.000 ± 0.000 | 0.1071 ± 0.0000 | 92 ± 0 | 3.68 ± 0.10 | 1.65 ± 0.02 | 42 ± 1 |

## Enantiomer 2 (test OE7; paper 0.08; measured peak 2.75 g/L, steepest fall 2.75 g/L/min)

| Model | seeds | Test outlet error | Train outlet error | Isotherm vs measured | Within 10 % | Spread | D (cm²/min) | Plates N | Peak (g/L) | Steepest fall (g/L/min) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ED model, measured isotherm, published D (no network) | 1 | 0.420 | 0.584 | - | - | 0.000 | 0.1071 | 92 | 1.59 | 0.92 | - |
| ED model, measured isotherm, D fitted on training runs (no network) | 1 | 0.284 | 0.550 | - | - | 0.000 | 0.0363 | 271 | 2.03 | 2.48 | - |
| B1 data only (no physics) | 5 | 0.091 ± 0.017 | 0.006 ± 0.001 | 0.997 ± 0.088 | 0.00 ± 0.00 | 6.220 ± 3.419 | 0.1071 ± 0.0000 | 92 ± 0 | 2.54 ± 0.07 | 3.07 ± 0.14 | 30 ± 22 |
| M1 free q* (PANACHE), published D | 5 | 0.075 ± 0.017 | 0.075 ± 0.019 | 0.284 ± 0.328 | 0.23 ± 0.16 | 1.072 ± 0.379 | 0.1071 ± 0.0000 | 92 ± 0 | 2.59 ± 0.03 | 2.27 ± 0.13 | 54 ± 42 |
| M1 free q*, D fitted | 5 | 0.066 ± 0.007 | 0.051 ± 0.017 | 0.249 ± 0.293 | 0.39 ± 0.27 | 0.701 ± 0.569 | 0.0025 ± 0.0024 | 10776 ± 10457 | 2.57 ± 0.05 | 2.61 ± 0.42 | 48 ± 28 |
| Langmuir PINN, D fitted | 5 | 0.264 ± 0.016 | 0.206 ± 0.015 | 0.075 ± 0.001 | 0.57 ± 0.03 | 0.000 ± 0.000 | 0.0391 ± 0.0011 | 251 ± 7 | 2.66 ± 0.04 | 1.34 ± 0.02 | 17 ± 6 |
| Monotone-isotherm PINN, D fitted | 5 | 0.064 ± 0.040 | 0.073 ± 0.040 | 0.059 ± 0.002 | 0.84 ± 0.06 | 0.000 ± 0.000 | 0.0336 ± 0.0011 | 293 ± 9 | 2.72 ± 0.03 | 2.17 ± 0.16 | 55 ± 29 |
| M3 q* = c f(c), published D | 5 | 0.321 ± 0.002 | 0.315 ± 0.002 | 0.060 ± 0.001 | 0.68 ± 0.05 | 0.000 ± 0.000 | 0.1071 ± 0.0000 | 92 ± 0 | 2.03 ± 0.02 | 0.77 ± 0.01 | 20 ± 3 |
| M3 q* = c f(c), D fitted | 5 | 0.055 ± 0.025 | 0.066 ± 0.027 | 0.059 ± 0.001 | 0.84 ± 0.06 | 0.000 ± 0.000 | 0.0336 ± 0.0011 | 292 ± 9 | 2.73 ± 0.03 | 2.18 ± 0.13 | 22 ± 1 |
| Monotone-isotherm PINN, published D | 5 | 0.324 ± 0.003 | 0.318 ± 0.003 | 0.060 ± 0.001 | 0.69 ± 0.04 | 0.000 ± 0.000 | 0.1071 ± 0.0000 | 92 ± 0 | 2.01 ± 0.03 | 0.76 ± 0.01 | 50 ± 10 |
