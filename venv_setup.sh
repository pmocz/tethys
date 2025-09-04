#!/bin/bash

# Create virtual environment on rusty
rm -fr $VENVDIR/tethys-venv

module purge
module load python/3.11
python -m venv --system-site-packages $VENVDIR/tethys-venv
source $VENVDIR/tethys-venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
