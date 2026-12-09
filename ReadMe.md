# Aphid–Hyperparasitoid Trophic Interactions

This repository contains the scripts used to generate and visualize the results presented in the forthcoming paper:

### *Hyperparasitoids and habitat complexity shape coexistence in aphid–parasitoid food webs.*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

![Ecology Letters Submitted](https://img.shields.io/badge/Ecology_Letters-Submitted-8C5A2B?style=for-the-badge)

The repository includes a numerical implementation of the **Gillespie stochastic simulation algorithm**, together with scripts for reading simulation outputs and generating the figures presented in the main text and Supplementary Material.

Additional notebooks exploring the analytical solutions and linear stability analysis of the model are also included in the `Code` folder.

---

## Table of Contents

1. [Software Requirements](#software-requirements)
2. [Installation](#installation)
3. [Running the Simulations](#running-the-simulations)
4. [Simulation Output](#simulation-output)
5. [Generating Figures](#generating-figures)
6. [Additional Files](#additional-files)
7. [Authorship](#authorship)
8. [Acknowledgments](#acknowledgments)
9. [License](#license)

---

## Software Requirements

The code was developed and tested using the following software:


[![Python Version](https://img.shields.io/badge/Python-3.6%2B-FFD43B?logo=python&logoColor=black)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/JupyterNotebook-7.5+-F37726?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Wolfram Mathematica](https://img.shields.io/badge/WolframMathematica-11.0+-FF0000?logo=wolfram&logoColor=white)](https://www.wolfram.com/mathematica/)
[![R Version](https://img.shields.io/badge/R-4.0%2B-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)

### Python Dependencies

The following Python packages are required:


[![UTF-8](https://img.shields.io/badge/UTF--8-100000?logo=unicode&logoColor=white)](https://www.unicode.org/standard/standard.html)
 

[![NumPy](https://img.shields.io/badge/NumPy-2.4.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.17.1-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.8-11557C?logo=matplotlib&logoColor=white)](https://matplotlib.org/)


[![Tqdm](https://img.shields.io/badge/Tqdm-4.67.3-01C0F6?logo=tqdm&logoColor=white)](https://tqdm.github.io/)
[![h5py](https://img.shields.io/badge/h5py-3.16.0-000000?logo=hdf5&logoColor=white)](https://www.h5py.org/)

### Installation

Install the required Python packages using:

```bash
pip install numpy==2.4.4 scipy==1.17.1 matplotlib==3.10.8 tqdm==4.67.3 h5py==3.16.0
```

---

## Running the Simulations

The main script implementing the Gillespie stochastic simulation algorithm is:

```text
gillespie_4.3.py
```

Run the script from the command line using:

```bash
python gillespie_4.3.py
```

The script performs a complete phase-diagram sweep over the parameter space:

$
f_a \times \varepsilon
$

The default configuration runs **2,000 simulations per parameter combination**.

### Simulation Parameters

The main simulation parameters are:

| Parameter | Default value | Description |
|:---|:--------------|:---|
| `--kappa` | 0.75          | Hyperparasitism-related model parameter |
| `--runs` | 2000          | Number of stochastic simulation runs |
| `model` | `hyper`           | Model configuration |

- The default values can be modified directly in the simulation script.

- The initial values of \(f_a\) and \(\epsilon\) must be strictly positive.

### Model Configurations

Two model configurations are available:

**1. `model = hyper` (default)**

This configuration establishes the initial conditions for the variables:

$
A_0,\ P_0,\ H_0,\ M_0,\ I_0
$

These initial conditions are taken from Table S3 of the Supplementary Material.

**2. `model = primary`**

This configuration establishes the initial conditions for simulations without hyperparasitoids (no-hypers environment).

---

## Simulation Output

After completing the parameter sweep, the simulation results are saved in an HDF5 (`.h5`) file.

The output filename follows the convention:

```text
[--kappa]_[--model]data_0_[# of grid points]_V2.h5
```

### HDF5 File Structure

The output file contains one HDF5 group for each combination of \(f_a\) and \(\epsilon\).

Each group is identified by its corresponding parameter coordinates.

For example:

```text
Group: eps_8.000/fa_2.4000
```

Each group contains the following datasets:

| Dataset | Shape | Data type | Description |
|:---|:---|:---|:---|
| `A0` | `()` | `int64` | Initial condition for A |
| `H0` | `()` | `int64` | Initial condition for H |
| `I0` | `()` | `int64` | Initial condition for I |
| `K` | `()` | `int64` | Model parameter K |
| `M0` | `()` | `int64` | Initial condition for M |
| `P0` | `()` | `int64` | Initial condition for P |
| `T_dev` | `()` | `float64` | Development time |
| `beta_M` | `()` | `float64` | Model parameter beta_M |
| `beta_W` | `()` | `float64` | Model parameter beta_W |
| `mean` | `(5, 500)` | `float64` | Mean population trajectories |
| `n_runs` | `()` | `int64` | Number of simulation runs |
| `probs` | `(4,)` | `float64` | Probability vector \(\pi\) |
| `r` | `()` | `float64` | Model parameter r |
| `sem` | `(5, 500)` | `float64` | Standard error of the mean |
| `t_a` | `()` | `float64` | Model parameter t_a |
| `t_grid` | `(500,)` | `float64` | Time grid |
| `tmax` | `()` | `int64` | Maximum simulation time |

The datasets `mean` and `sem` contain the mean population trajectories and their corresponding standard errors, respectively, calculated across the number of simulation runs specified by `--runs`.

The dataset `probs` stores the probability vector \(\pi\), defined in the Supplementary Material, for each combination of \(f_a\) and \(\epsilon\).

Thus, each HDF5 group contains the parameter values, initial conditions, probability vector, and population statistics associated with a specific point in the phase diagram.


---

## Generating Figures

The figures presented in the main text and Supplementary Material are generated using the corresponding Python scripts.

These scripts require the HDF5 output files generated by `gillespie_4.3.py`, except where otherwise specified.

To generate the figures, specify the path to the corresponding `.h5` files in the figure scripts.

### Figure Scripts and Required Simulation Data

| Script | Required simulation data                                                          |
|:---|:----------------------------------------------------------------------------------|
| `Fig_S1.py` | `model = primary`, `kappa = 0`; and `model = hyper`, `kappa = 0.25, 0.5, 0.75, 1` |
| `Fig_S3.py` | No input files required. Generates the analytical solution of the model.          |
| `Fig_4.py` | `model = hyper`, `kappa = 0.75`; and `model = primary`, `kappa = 0`               |
| `Fig_5.py` | Same simulation files required for `Fig_4.py`.                                    |

**Note:** The `primary` configuration corresponds to simulations without hyperparasitoids, whereas the `hyper` configuration includes hyperparasitoids.

---

## Additional Files

The `Code` folder also contains supplementary files used during the development and analysis of the model.

| File | Description |
|:---|:---|
| `Analysis.ipynb` | Jupyter notebook used to investigate the analytical solutions and linear stability of the model. |
| `Aphids1.nb` | Mathematica notebook used for analytical calculations and linear stability analysis. |
| `gillespie_2.py` | Older version of the Gillespie algorithm. This implementation does not include the hyperparasitized aphid compartment \(I\). |

These files are not required to run the simulations or generate the figures.

---

## Authorship


| Author | ORCID |
| :--- | :--- |
| **Gabriele Bolletta** | [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--9767--3395-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-9767-3395) |
| **Nathan O. Silvano** *(maintainer)* | [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--9385--4459-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-9385-4459) |
| **Nikitas Kyriakidis** | [![ORCID](https://img.shields.io/badge/ORCID-0009--0001--1873--1122-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0001-1873-1122) |
| **Enric Frago** | [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--8817--1303-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-8817-1303) |
| **Nina X. Zhang** | [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--5002--6223-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-5002-6223) |
| **Felix J.J.A. Bianchi** | [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--5947--9405-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-5947-9405) |
| **Erik H. Poelman** | [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--3285--613X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-3285-613X) |
---

## Acknowledgments

This publication is part of the project CropMix with file number NWA.1389.20.160 of the research programme Research along Routes by Consortia (NWA-ORC) in the context of the Dutch Research Agenda, which is (partly) financed by the Dutch Research Council (NWO) (https://doi.org/10.61686/OAAGG97533). NOS acknowledges funding from the Spanish Ministerio de Ciencia, Innovación y Universidades (MICIU/AEI/10.13039/501100011033) through the María de Maeztu project CEX2021-001164-M. NXZ acknowledges funding from the Swedish Research Council Formas. 

---

## License

This project is licensed under the MIT License.

Copyright (c) 2026 Nathan de Oliveira Silvano.
