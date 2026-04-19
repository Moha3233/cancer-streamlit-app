import numpy as np

def prepare_input(sample, FEATURES, sidebar):
    values = []

    for feature in FEATURES:
        val = sidebar.number_input(
            feature,
            value=float(sample[feature]) if sample is not None else 0.0
        )
        values.append(val)

    return np.array([values])