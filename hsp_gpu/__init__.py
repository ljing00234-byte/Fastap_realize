"""GPU port of the HSP stage-one interface; not an upstream-exact reproduction.

Importing the package does not initialize CUDA, instantiate an environment,
allocate policy parameters, or start training.
"""

IMPLEMENTATION_VERSION = "hsp-gpu-s1-v1"
HSP_SOURCE_COMMIT = "79be728dafaa6217cc15d285525bb4dc149bdeda"
