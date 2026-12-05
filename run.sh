#!/bin/bash
BEAM=2 DEBUG=1 srun -u --gres=mps:25 python3 model.py train log
