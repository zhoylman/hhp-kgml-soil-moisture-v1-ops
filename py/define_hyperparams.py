"""Architecture hyperparameters for the soil-moisture TemporalUNet.

These define the shape of the network and MUST match the values the k-fold
weights were trained with, or the state_dict will fail to load. Read by
py/raster_inference.py's build_model_from_state_dict() via getattr().

Inference-only: training-specific params (epochs, LR schedule, loss functions)
live in the research repo and are intentionally omitted here.
"""

# Output size (regression: a single VWC value per timestep).
num_classes = 1

# Input forcing channels per timestep. The engine also falls back to 61 if this
# is absent; we set it explicitly to be unambiguous. Must equal the GeoTIFF's
# channels_per_step (the frozen 61-band forcing order).
input_size = 61

# Encoder/decoder capacity. Channel ladder is 61 -> 192 -> 384 -> 768 -> 1536.
max_channels = 1536

# Dropout is inactive at eval() time and has no parameters, so it does not
# affect loaded weights or outputs; kept at the training value for fidelity.
dropout = 0.1
