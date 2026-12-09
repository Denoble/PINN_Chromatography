# Real-data results (Troeger's base enantiomers, Mihlbachler et al. 2002)

Test = the paper's held-out run (enantiomer 1: OE3; enantiomer 2: OE7), never used in training. Mean ± SD over seeds. Published PANACHE test errors: 0.03 (OE3), 0.08 (OE7).


## Enantiomer 1 (test OE3; paper 0.03; measured peak 5.02 g/L, steepest fall 3.15 g/L/min)

| Model | seeds | Test outlet error | Train outlet error | Isotherm vs measured | Within 10 % | Spread | D (cm²/min) | Plates N | Peak (g/L) | Steepest fall (g/L/min) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ED model, measured isotherm, published D (no network) | 1 | 0.396 | 0.454 | - | - | 0.000 | 0.1071 | 92 | 2.97 | 1.54 | - |
| ED model, measured isotherm, D fitted on training runs (no network) | 1 | 0.313 | 0.276 | - | - | 0.000 | 0.0162 | 608 | 4.53 | 5.78 | - |

## Enantiomer 2 (test OE7; paper 0.08; measured peak 2.75 g/L, steepest fall 2.75 g/L/min)

| Model | seeds | Test outlet error | Train outlet error | Isotherm vs measured | Within 10 % | Spread | D (cm²/min) | Plates N | Peak (g/L) | Steepest fall (g/L/min) | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ED model, measured isotherm, published D (no network) | 1 | 0.420 | 0.584 | - | - | 0.000 | 0.1071 | 92 | 1.59 | 0.92 | - |
| ED model, measured isotherm, D fitted on training runs (no network) | 1 | 0.284 | 0.550 | - | - | 0.000 | 0.0363 | 271 | 2.03 | 2.48 | - |
