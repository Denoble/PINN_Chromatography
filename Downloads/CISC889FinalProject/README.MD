# Physics-Informed Neural Network for Binary Chromatography

## 1. Project Overview

This project investigates the application of Physics-Informed Neural Networks (PINNs) to binary chromatography. The objective is to develop a neural network that predicts the spatiotemporal concentration profiles of two competing chemical components while incorporating the governing transport and adsorption physics.

The project uses synthetic chromatography data generated using a conservative finite-volume numerical solver. This provides a controlled benchmark for evaluating whether a PINN can learn chromatography dynamics from outlet concentration measurements while satisfying the underlying physical equations.

## 2. Problem Formulation

Binary chromatography involves the transport and adsorption of two components through a packed column. Their concentrations are governed by:

\[
\frac{\partial(c_i+Fq_i)}{\partial t}
+\frac{\partial J_i}{\partial z}=0
\]

where:

\[
J_i=uc_i-D_{ax}\frac{\partial c_i}{\partial z}
\]

Here:

- \(c_i\): Mobile-phase concentration of component \(i\).
- \(q_i\): Adsorbed-phase concentration.
- \(F\): Phase ratio.
- \(u\): Interstitial velocity.
- \(D_{ax}\): Axial dispersion coefficient.
- \(z,t\): Spatial and temporal coordinates.

The benchmark uses a competitive Langmuir adsorption model:

\[
q_i=\frac{H_i b_i c_i}
{1+b_1c_1+b_2c_2}
\]

The PINN approximates the concentration and adsorption profiles while minimizing data-fitting error and physics-based residuals.

## 3. Methodology

The implementation follows these stages:

1. **Synthetic data generation:** Generate binary chromatography simulations using a finite-volume solver.
2. **Data preparation:** Load and preprocess outlet concentration measurements, normalize inputs, and separate independent simulation runs into training, validation, and test sets.
3. **Neural network architecture:** Implement concentration and adsorption networks using PyTorch.
4. **Physics-informed learning:** Incorporate the governing PDE, inlet boundary condition, outlet boundary condition, and initial condition into the loss function.
5. **Model training:** Optimize the combined data and physics losses using Adam, learning-rate scheduling, and early stopping.
6. **Evaluation:** Assess predictions on held-out simulation runs and compare predicted outlet concentrations against clean reference measurements.

The dimensionless governing equation is:

\[
\frac{\partial c_i}{\partial s}
+F\frac{\partial q_i}{\partial s}
+\frac{\partial c_i}{\partial x}
-\frac{1}{Pe}\frac{\partial^2c_i}{\partial x^2}=0
\]

The total objective combines:

\[
\mathcal{L}=
\lambda_d\mathcal{L}_{data}
+\lambda_p\mathcal{L}_{PDE}
+\lambda_b\mathcal{L}_{boundary}
+\lambda_i\mathcal{L}_{initial}
\]

## 4. Repository Structure

```text
binary-chromatography-pinn/
│
├── data/
│   └── synthetic/
│       ├── synthetic_outlet_curves.csv
│       ├── synthetic_spatiotemporal_fields.csv
│       ├── synthetic_inlet_conditions.csv
│       ├── simulation_design.csv
│       ├── solver_diagnostics.csv
│       └── dataset_manifest.json
│
├── notebooks/
│   └── chromatography_pinn.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── network.py
│   ├── physics.py
│   ├── training.py
│   └── evaluation.py
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── requirements.txt
└── README.md
```

## 5. Reproducing the Main Results

### Requirements

- Python 3.10+
- PyTorch
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

### Execution

1. Obtain or generate the synthetic dataset and place the CSV files in `data/synthetic/`.
2. Run data preprocessing to pivot the outlet measurements, normalize features, and split data by simulation run.
3. Initialize the concentration and adsorption networks.
4. Configure the physical parameters and boundary conditions.
5. Train the PINN using the training dataset and randomly sampled physics collocation points.
6. Evaluate the trained model on held-out simulation runs.
7. Generate prediction plots and evaluation metrics.

Run the main notebook:

```bash
jupyter notebook notebooks/chromatography_pinn.ipynb
```

For reproducibility, use the documented random seed, retain the same dataset and train/validation/test split, and record the PyTorch version, device, hyperparameters, and model checkpoint.

## 6. Benchmark Configuration

| Parameter | Value |
|---|---:|
| Number of simulations | 32 |
| Finite-volume cells | 80 |
| Spatial column length | 25 cm |
| Interstitial velocity | 0.2507 cm/s |
| Porosity | 0.40 |
| Axial dispersion coefficient | 0.00087 cm²/s |
| Phase ratio | 1.5 |
| Simulation duration | 800 s |
| Time points per simulation | 401 |
| Random seed | 20261202 |

## 7. Evaluation

Model performance is assessed using:

- Root Mean Squared Error (RMSE).
- Coefficient of determination (\(R^2\)).
- PDE residual error.
- Inlet, outlet, and initial-condition constraint errors.
- Comparison of predicted and reference outlet concentration profiles.

No final performance values are reported until model training and independent testing have been completed.

## 8. Limitations and Future Work

- The current benchmark uses synthetic rather than experimental measurements.
- The adsorption model uses competitive Langmuir behavior and does not reproduce the cooperative or inflected adsorption behavior described in the PANACHE experimental context.
- Mesh convergence of the finite-volume reference solver requires further verification.
- Future work includes evaluating alternative adsorption models, testing experimental datasets, improving parameter identification, and assessing generalization to unseen feed conditions.

## 9. Reproducibility and Scientific Scope

This project provides a controlled computational benchmark for studying physics-informed learning in binary chromatography. Results should be interpreted within the assumptions of the synthetic data-generation process and the selected adsorption model. The synthetic benchmark does not, by itself, establish experimental validity or generalization to real chromatography systems.
