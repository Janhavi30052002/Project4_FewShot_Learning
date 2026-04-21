# Taxi Driver Verification using Siamese LSTM

A deep learning project for **driver verification from taxi trajectory data** using a **Siamese LSTM neural network**. The system learns to determine whether two driving trajectories belong to the same driver by comparing temporal movement patterns.

---

## Project Overview

This project focuses on **trajectory-based driver identification and verification** using sequential GPS and behavioral features extracted from taxi trip data.

The workflow includes:

* **Feature extraction** from raw GPS trajectory logs
* **Trajectory slicing** into fixed-length sequences
* **Pair generation** for positive and negative samples
* **Siamese LSTM model training**
* **Model testing and accuracy evaluation**

The objective is to classify whether two trajectory segments belong to the **same driver (positive pair)** or **different drivers (negative pair)**.

---

## Project Structure

```bash
.
├── main.py                     # Entry point for training and testing
├── model.py                    # Siamese LSTM model architecture
├── test.py                     # Model evaluation pipeline
├── extract_feature.py          # Feature engineering from raw trajectories
├── generate_paired_traj.py     # Positive/negative pair generation
├── train.py                    # Training logic (required)
├── train_data.pkl              # Raw training trajectory data
├── train400_feature_all.pkl    # Processed trajectory features
└── README.md
```

---

## Features Used

Each trajectory is transformed into the following engineered features:

* **distance** → Haversine distance between consecutive GPS points
* **speed** → Speed derived from distance and time difference
* **status** → Taxi operational status
* **time_code** → Time-of-day encoding
* **is_workday** → Weekday vs weekend indicator
* **area_block** → Geographic region encoding

Each trajectory is segmented into **fixed-length sequences of 100 time steps**.

---

## Model Architecture

The project uses a **Siamese LSTM network**, where:

* Two trajectory sequences are passed through a **shared LSTM encoder**
* Latent representations are compared
* A similarity score is generated
* Binary prediction is made

This architecture is ideal for **pairwise verification tasks**.

---

## How It Works

### 1. Feature Extraction

Run:

```bash
python extract_feature.py
```

This script:

* loads raw trajectory data
* performs feature engineering
* slices sequences into length 100
* saves processed features

---

### 2. Generate Training Pairs

Run:

```bash
python generate_paired_traj.py
```

This creates:

* **positive pairs** → same driver
* **negative pairs** → different drivers

Saved output:

```bash
X_Y_train400_pairs.pkl
```

---

### 3. Train the Model

Run:

```bash
python main.py train
```

This starts model training using the Siamese LSTM network.

---

### 4. Test the Model

Run:

```bash
python main.py test --test_dir ./test_data
```

Expected output:

```bash
Accuracy=0.XXXX
```

---

## Requirements

Install dependencies:

```bash
pip install torch pandas numpy tqdm
```

---

## Applications

This project can be extended for:

* **driver authentication systems**
* **fleet management analytics**
* **fraud detection in taxi/logistics services**
* **driver behavior profiling**
* **trajectory similarity learning**

---

## Future Improvements

Possible enhancements:

* Attention-based Siamese networks
* Transformer-based sequence modeling
* Better geographic feature encoding
* Data augmentation for trajectory sequences
* Real-time verification pipeline

---

## Author

**Janhavi Belnekar**

Graduate Project –Big Data Analytics

---

## License

This project is for academic and research purposes.
