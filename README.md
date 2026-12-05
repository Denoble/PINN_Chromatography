# Physics-Informed Neural Network for Binary Chromatography

## 1. Project Overview

This project investigates the application of Physics-Informed Neural Networks (PINNs) to binary chromatography. The objective is to predict the concentration profiles of two chemical components during transport and adsorption through a chromatographic column while incorporating the governing physical equations into neural network training.

The project uses synthetic chromatography data generated using a finite-volume numerical solver to provide a controlled environment for developing and evaluating the PINN.

## 2. Problem Formulation

Binary chromatography involves the simultaneous transport and adsorption of two components through a packed column.

The governing conservation equation is:

$$
\frac{\partial(c_i+Fq_i)}{\partial t} +\frac{\partial J_i}{\partial z}=0
$$

where:

$$
J_i=uc_i-D_{ax}\frac{\partial c_i}{\partial z}
$$

Here, $c_i$ represents mobile-phase concentration, $q_i$ represents adsorbed-phase concentration, $F$ is the phase ratio, $u$ is interstitial velocity, and $D_{ax}$ is axial dispersion.

The synthetic benchmark uses a competitive Langmuir adsorption model:

$$
q_i=\frac{H_i b_i c_i}{1+b_1c_1+b_2c_2}
$$



The PINN learns concentration and adsorption behavior by combining data-driven learning with physical constraints.

## 3. Methodology

The project follows these stages:

1. **Synthetic data generation:** Generate binary chromatography data using a conservative finite-volume solver.
2. **Data preprocessing:** Load and transform outlet concentration measurements, normalize model inputs, and split observations by simulation run.
3. **Network architecture:** Implement concentration and adsorption neural networks using PyTorch.
4. **Physics-informed learning:** Incorporate the governing PDE, inlet boundary condition, outlet boundary condition, and initial condition into the training objective.
5. **Model training:** Train using Adam optimization, learning-rate scheduling, and early stopping.
6. **Evaluation:** Evaluate predictions using regression metrics and assess the physical consistency of the learned solution.

The dimensionless governing equation is:

$$
\frac{\partial c_i}{\partial s} + F\frac{\partial q_i}{\partial s} + \frac{\partial c_i}{\partial x} - \frac{1}{Pe}\frac{\partial^2 c_i}{\partial x^2} = 0
$$

The combined training objective is:

$$
\mathcal{L} = \lambda_d\mathcal{L}_{\mathrm{data}} + \lambda_p\mathcal{L}_{\mathrm{PDE}} + \lambda_b\mathcal{L}_{\mathrm{boundary}} + \lambda_i\mathcal{L}_{\mathrm{initial}}
$$



## 4. Repository Structure

```text
binary-chromatography-pinn/
│
├── data/
│   └── synthetic/
│       ├── synthetic_outlet_curves.csv
│       ├── synthetic_spatiotemporal_fields.csv
│       ├── synthetic_inlet_conditions.csv
│       └── dataset_manifest.json
│
├── chromatography_pinn.ipynb
│
├── requirements.txt
└── README.md
```

*The structure above reflects the current project organization; update paths if the repository uses a different layout.*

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

1. Obtain the synthetic dataset and place the CSV files in `data/synthetic/`.
2. Run the notebook to load and preprocess the outlet measurements.
3. Normalize the input features and concentration targets.
4. Split the dataset into training, validation, and test sets by simulation run.
5. Initialize the concentration and adsorption networks.
6. Configure the governing equations, physical parameters, and boundary conditions.
7. Train the PINN using data observations and randomly sampled physics collocation points.
8. Evaluate the trained model using the implemented regression metrics.

Run the main notebook:

```bash
jupyter notebook chromatography_pinn.ipynb
```

For reproducibility, retain the same dataset, random seed, data split, model configuration, and training hyperparameters.

## 6. Benchmark Configuration

| Parameter | Value |
|---|---:|
| Number of simulations | 32 |
| Finite-volume cells | 80 |
| Column length | 25 cm |
| Interstitial velocity | 0.2507 cm/s |
| Porosity | 0.40 |
| Axial dispersion coefficient | 0.00087 cm²/s |
| Phase ratio | 1.5 |
| Simulation duration | 800 s |
| Time points per simulation | 401 |
| Random seed | 20261202 |

## 7. Current Evaluation Metrics

The current implementation includes:

- **Mean Squared Error (MSE):** Measures the average squared difference between predicted and reference concentrations.
- **Root Mean Squared Error (RMSE):** Measures prediction error in the scale of the concentration target.
- **Coefficient of Determination (\(R^2\)):** Measures how well the predictions explain the variance in the reference values.

Additional physical-constraint diagnostics and graphical comparisons have not yet been implemented.

## 8. Limitations and Future Work

- The current benchmark uses synthetic rather than experimental measurements.
- The adsorption model uses competitive Langmuir behavior and does not reproduce the cooperative or inflected adsorption behavior described in the PANACHE experimental context.
- Mesh convergence of the finite-volume reference solver requires further verification.
- Future work includes implementing PDE residual diagnostics, inlet/outlet boundary-condition errors, initial-condition errors, and plots comparing predicted and reference outlet concentration profiles.
- Further work will investigate alternative adsorption models, parameter identification, and generalization to unseen feed conditions.

## 9. Scientific Scope

This project provides a computational benchmark for investigating physics-informed learning in binary chromatography. Its results should be interpreted within the assumptions of the synthetic data-generation process and the selected adsorption model. Performance on synthetic data alone does not establish experimental validity or generalization to real chromatography systems.
