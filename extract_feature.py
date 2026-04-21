import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
from math import radians, cos, sin, asin, sqrt


def get_time_code(dt):
    hour = dt.hour

    if hour < 8:
        return 0.0
    elif hour < 16:
        return 0.5
    else:
        return 1.0


def area_block(lon, lat):
    if lon < 113.8 or lat < 22.45 or lon > 114.3 or lat > 22.85:
        return -1.0

    lon_val = int((lon - 113.8) / 0.1)
    lat_val = int((lat - 22.45) / 0.1)

    return (lon_val + lat_val * 6) / 30.0


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(
        radians,
        [lon1, lat1, lon2, lat2]
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    )

    c = 2 * asin(sqrt(a))

    return 6371 * c


def process_pickle(file_name):
    with open(file_name, "rb") as f:
        raw_data = pickle.load(f)

    processed = {}

    for driver in tqdm(raw_data.keys()):
        driver_sequences = []

        for traj in raw_data[driver]:
            df = pd.DataFrame(
                traj,
                columns=[
                    "plate",
                    "longitude",
                    "latitude",
                    "second_since_midnight",
                    "status",
                    "time",
                ],
            )

            df["time"] = pd.to_datetime(df["time"])

            df["time_diff"] = df["time"].diff().dt.total_seconds()
            df["longitude_shift"] = df["longitude"].shift(1)
            df["latitude_shift"] = df["latitude"].shift(1)

            df = df.dropna()

            df["distance"] = df.apply(
                lambda row: haversine(
                    row["longitude"],
                    row["latitude"],
                    row["longitude_shift"],
                    row["latitude_shift"],
                ),
                axis=1,
            )

            df["speed"] = (
                df["distance"] / (df["time_diff"] + 1e-8)
            ) * 3600

            df["time_code"] = df["time"].apply(get_time_code)

            df["is_workday"] = df["time"].dt.weekday.apply(
                lambda x: 1.0 if x < 5 else 0.0
            )

            df["area_block"] = df.apply(
                lambda row: area_block(
                    row["longitude"],
                    row["latitude"]
                ),
                axis=1,
            )

            # Normalize numerical features
            df["distance"] = (
                df["distance"] - df["distance"].mean()
            ) / (df["distance"].std() + 1e-8)

            df["speed"] = (
                df["speed"] - df["speed"].mean()
            ) / (df["speed"].std() + 1e-8)

            features = df[
                [
                    "distance",
                    "speed",
                    "status",
                    "time_code",
                    "is_workday",
                    "area_block",
                ]
            ].values.tolist()

            for i in range(0, len(features), 100):
                seq = features[i: i + 100]

                if len(seq) < 100:
                    seq += [[0.0] * 6] * (100 - len(seq))

                driver_sequences.append(seq)

        processed[driver] = driver_sequences

    return processed
