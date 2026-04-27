# Reversible-Jump-With-No-Regrets Supplement

Supplement to the manuscript ``Reversible Jump MCMC With No Regrets: Bayesian Variable Selection Using Mixtures of Mutually Singular Distributions''.

This repository contains the analysis scripts used to produce the results in the main paper.

## Quick start

To install all required packages, start Julia, enter `Pkg' mode with `]` and run
```julia-repl
pkg> activate .
pkg> instantiate
```
which should install all required packages. Note that all analyses were done with Julia 1.12.6. A complete list of the dependencies can also be found in the file `Manifest.toml`.

To set up the R dependency, start R in the R directory, install `renv` and run `renv::restore()`.

## Repository structure

```
.
├── datasets
│   ├── healthcare
│   └── sleep_memory_recall
│       └── recall_data
├── figures
├── R
│   └── renv
│       ├── library
│       └── staging
├── scripts
├── src
│   ├── gpcm
│   ├── linear
│   ├── logistic
│   └── utils
├── tables
├── test
│   └── scripts
└── validation
```

The folder `scripts` contains the high level files which recreate the results from the manuscript. Running these files will populate `tables` and `figures` with results. The algorithms themselves are implemented within the `src` directory. The folder `validation` contains qmd files and rendered html output that provides a more thorough validation of the algorithms and a comparison with a reference implementation for the sampling from the full conditional distributions. The folder `datasets` contains the datasets used. Please read `datasets/README.md` links to the original archive and/or paper.
