import numpy as np


def generate_pairs(data, total_pairs=20000):
    half = total_pairs // 2
    drivers = list(data.keys())

    X = []
    y = []

    # positive pairs
    for _ in range(half):
        d = np.random.choice(drivers)

        if len(data[d]) < 2:
            continue

        i, j = np.random.choice(
            len(data[d]),
            2,
            replace=False
        )

        X.append([data[d][i], data[d][j]])
        y.append(1)

    # negative pairs
    for _ in range(half):
        d1, d2 = np.random.choice(
            drivers,
            2,
            replace=False
        )

        i = np.random.randint(len(data[d1]))
        j = np.random.randint(len(data[d2]))

        X.append([data[d1][i], data[d2][j]])
        y.append(0)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    # shuffle
    idx = np.random.permutation(len(y))

    return X[idx], y[idx]
