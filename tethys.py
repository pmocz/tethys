import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import numpy as np
import matplotlib.pyplot as plt
import time
import os
import argparse

"""
Tethys: A simple Smoothed Particle Hydrodynamics code in JAX

Philip Mocz (2025), @pmocz
Flatiron Institute

Example Usage:

python tethys.py --res 1
python tethys.py --res 1 --show

"""


# command line input:
parser = argparse.ArgumentParser(description="Tethys: differentiable SPH")
parser.add_argument("--res", type=int, default=1, help="Resolution boost")
parser.add_argument("--show", action="store_true", help="Show live plots during run")
args = parser.parse_args()

# Enable for double precision
# jax.config.update("jax_enable_x64", True)





def main():
    """Main physics simulation."""

    return


if __name__ == "__main__":
    main()
