# Sequence-dependent properties of 2 partially active copolymers using a VAE

This repository contains the code used in our study, *“Discovery of sequence-dependent conformational properties of 2 partially active copolymers using variational autoencoder.”*

## Source code

The `source` folder contains the Python script for optimizing the radius of gyration `Rg_minimization.py` and the Jupyter notebooks with the VAE source code. To run the optimization script, download `vae_polymer_model_4dim.pth` and place it in the same folder as the script.

We also include a script for maximizing Wh1 'loop_maximization.py' to demonstrate the versatility of the approach.

An additional VAE model 'vae_different_A_fraction_lat_6_30k.pth' is available for optimization. It was trained on a more diverse dataset in which the fraction of A monomers ranged from 0.1 to 0.9.

## LAMMPS inputs

The `lammps_input` folder contains the LAMMPS input files. The optimization script generates `poly.ml` automatically.

The custom LAMMPS fix for overdamped active Brownian dynamics comes from [FJMOORE/ABP_LAMMPS](https://github.com/FJMOORE/ABP_LAMMPS).

## Contact

For questions about the code, you can email me at <kaluga.mv23@physics.msu.ru> or my research advisor at <buglakov@polly.phys.msu.ru>.
