#!/bin/bash
DEV=CUDA BEAM=2 DEFAULT_FLOAT=bfloat16 DEBUG=1 srun -u --gres=mps:100 --cpus-per-task=4 python3 train.py --log # --dataset "climbmix"
