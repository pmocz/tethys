# tethys

[Philip Mocz (@pmocz)](https://github.com/pmocz/)

(c) 2025

A simple differentiable Smoothed Particle Hydrodynamics code in JAX

## How to Run (Locally)

Check out the code: 

```console
git clone git@github.com:pmocz/tethys.git
```

Go into the folder:

```console
cd tethys
```

Install dependencies:

```console
pip install -r requirements.txt
```

Run the simulation:

```console
python tethys.py --show
```

## How to Run (On Rusty)

Check out the code: 

```console
git clone git@github.com:pmocz/tethys.git
```

Go into the folder:

```console
cd tethys
```

Make a virtual environment (first make sure your `~/.bashrc` file contains `export VENVDIR=/mnt/home/USER_NAME/FOLDER_TO_YOUR_ENVIRONMENTS`) -- this is a one-time setup:

```console
./venv_setup.sh
```

Submit a job:

```console
sbatch sbatch_rusty.sh
```

## Plot checkpoints

Plot the results by running the script:

```console
python plot_checkpoints.py
```

Below is an example of a snapshot from a simulation:

![Example output figure](example_output.png)
