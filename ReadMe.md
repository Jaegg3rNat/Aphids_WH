
# Aphids hypers trophic interaction

This project contains the scripts used to generate and visualize the results presented in the fourthcoming paper:

### **_Hyperparasitoids and habitat complexity shape coexistence in aphid-parasitoid food webs._**

----------------------


[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

![EcologyLetters Submitted](https://img.shields.io/badge/Ecology_Letters-Submitted-8C5A2B?style=for-the-badge)



####  It includes a numerical implementation of the Gillespie algorithm. The figures scripts used to read the data and generate the figures. 
Extra notebooks used to study the analytical solutions and linear stability analysis of the model are also included in the `Code` folder.

--------------------

## Softwares used

[![Python Version](https://img.shields.io/badge/Python-3.6%2B-FFD43B?logo=python&logoColor=black)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/JupyterNotebook-7.5+-F37726?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Wolfram Mathematica](https://img.shields.io/badge/WolframMathematica-11.0+-FF0000?logo=wolfram&logoColor=white)](https://www.wolfram.com/mathematica/)
[![R Version](https://img.shields.io/badge/R-4.0%2B-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)

### Python Modules+Version Used

[![UTF-8](https://img.shields.io/badge/UTF--8-100000?logo=unicode&logoColor=white)](https://www.unicode.org/standard/standard.html)
 

[![NumPy](https://img.shields.io/badge/NumPy-2.4.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.17.1-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.8-11557C?logo=matplotlib&logoColor=white)](https://matplotlib.org/)


[![Tqdm](https://img.shields.io/badge/Tqdm-4.67.3-01C0F6?logo=tqdm&logoColor=white)](https://tqdm.github.io/)
[![h5py](https://img.shields.io/badge/h5py-3.16.0-000000?logo=hdf5&logoColor=white)](https://www.h5py.org/)

```
pip install numpy==2.4.4 scipy==1.17.1 matplotlib==3.10.8 tqdm==4.67.3 h5py==3.16.0
```
--------------------------
<!---
[ ![PRE Submitted](https://img.shields.io/badge/PRE-Submitted-8C5A2B?style=for-the-badge)
[ ![PRE Under Review](https://img.shields.io/badge/PRE-Under%20Review-8B0000?style=for-the-badge)]]
[![PRE Accepted](https://img.shields.io/badge/PRE-Accepted-8B1A1A?style=for-the-badge)]
-->
<!---
[![PRE Published](https://img.shields.io/badge/PRE-Published-1591EA?style=for-the-badge)](https://doi.org/10.1103/nt3t-jhxr) 
[![arXiv](https://img.shields.io/badge/arXiv-2510.25454-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.25454)
-->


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


## Acknowledgments
N.S. acknowledge funding by the Spanish
Ministerio de Ciencia, Innovación y Universidades (MICIU/AEI/10.13039/501100011033) through the Maria
de Maeztu project CEX2021-001164-M.

## License

This project is licensed under the MIT License.

Copyright (c) 2026 Nathan de Oliveira Silvano


## Usage

The main script to run the Gillespie stochastic algorithm is the 
`gillespie_4.3.py`
To run in command line, use the following command:

```
python gillespie_4.3.py
```

The code runs the entire phase diagram sweep `f_a [range] x epsilon [range]`
for `N= 2000` (as default) simulations and saves the results in a `.h5` output file.

It contains the probability vector ($\pi$) defined in the Supplementary Material for each pair `fa x epsilon`.
Jointly has the mean population trajectories taken by the `--runs` parameter.

The default parameters can be changed in the script.

The `model = mix` parameter is set as default. It estabilishes the inital conditions of the variable `A0, P0, H0, M0,I0`.

If `model = cabbage` the initial condition set the no Hypers environment sweep.


- `--kappa = 1` as default
- `--runs = 2000` as default

`f_a` and `epsilon` initial point must be defined $> 0$.

### Figures


The figures of the Supplemantary Material and the main text are generated once the output `.h5` file is created.

To generate the figures, the only requirement is to specify the path to where the `NAME.h5` file is located.

#### Extras
The `Code` folder contains two files:

`Analysis.ipynb` and `Aphids1.nb`. Both files can be ignored for simulation purposes and are notebooks used while studying the analytical solutions and linear stability analysis of the model.

`gillespie_2.py` is an older version of the Gillespie algorithm. It does not consider the hyperparasitized aphids compartment $I$.
