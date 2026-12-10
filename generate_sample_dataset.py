"""
Generate a realistic sample network flow dataset for demo purposes.
Mimics CIC-IDS2017 column structure and attack class distribution.

Run this script to create a sample CSV in the uploads/ folder:
    python generate_sample_dataset.py

For the REAL datasets, download from:
  - CIC-IDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
    OR Kaggle: https://www.kaggle.com/datasets/cicdataset/cicids2017
  - UNSW-NB15: https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15
"""

import os
import numpy as np
import pandas as pd

def generate_sample_dataset(n_samples=10000, output_dir='uploads', seed=42):
    """Generate a realistic CIC-IDS2017-style network flow dataset."""
    np.random.seed(seed)

    # Class distribution mimicking CIC-IDS2017 (imbalanced)
    classes = ['BENIGN', 'DDoS', 'PortScan', 'Bot', 'Web Attack - Brute Force',
               'Web Attack - XSS', 'FTP-Patator', 'SSH-Patator', 'DoS Hulk',
               'DoS GoldenEye', 'DoS slowloris', 'DoS Slowhttptest',
               'Heartbleed', 'Infiltration']
    probs = np.array([0.50, 0.12, 0.10, 0.06, 0.04, 0.03, 0.03, 0.03,
                     0.03, 0.02, 0.015, 0.01, 0.005, 0.005])
    probs = probs / probs.sum()

    labels = np.random.choice(classes, size=n_samples, p=probs)

    # Generate timestamps spanning 5 days
    base_time = pd.Timestamp('2024-07-03 09:00:00')
    timestamps = [base_time + pd.Timedelta(seconds=i * np.random.uniform(0.5, 3.0))
                  for i in range(n_samples)]

    # Attack-dependent feature generation for realism
    data = {' Timestamp': timestamps}

    # Flow-level features (CIC-IDS2017 column names)
    for i, label in enumerate(labels):
        is_attack = label != 'BENIGN'
        is_dos = 'DoS' in label or 'DDoS' in label
        is_scan = 'Scan' in label or 'Patator' in label
        is_web = 'Web' in label
        is_bot = label == 'Bot'

    # Vectorized feature generation
    is_attack = labels != 'BENIGN'
    is_dos = np.array(['DoS' in l or 'DDoS' in l for l in labels])
    is_scan = np.array(['Scan' in l or 'Patator' in l for l in labels])
    is_web = np.array(['Web' in l for l in labels])
    is_bot = np.array([l == 'Bot' for l in labels])

    def gen_feature(benign_params, attack_params, attack_mask=is_attack):
        """Generate feature with different distributions for benign vs attack."""
        values = np.where(
            attack_mask,
            np.random.lognormal(attack_params[0], attack_params[1], n_samples),
            np.random.lognormal(benign_params[0], benign_params[1], n_samples)
        )
        return np.clip(values, 0, 1e12)

    data[' Flow Duration'] = gen_feature((11, 2), (8, 3))
    data[' Total Fwd Packets'] = np.where(is_dos, np.random.poisson(50, n_samples),
                                           np.random.poisson(8, n_samples))
    data[' Total Backward Packets'] = np.where(is_attack,
                                                np.random.poisson(3, n_samples),
                                                np.random.poisson(6, n_samples))
    data['Total Length of Fwd Packets'] = data[' Total Fwd Packets'] * np.random.uniform(40, 1500, n_samples)
    data[' Total Length of Bwd Packets'] = data[' Total Backward Packets'] * np.random.uniform(40, 1200, n_samples)

    data[' Fwd Packet Length Max'] = gen_feature((6, 1.5), (5, 2))
    data[' Fwd Packet Length Min'] = np.random.exponential(20, n_samples)
    data[' Fwd Packet Length Mean'] = gen_feature((5, 1), (4, 1.5))
    data[' Fwd Packet Length Std'] = gen_feature((4, 1.5), (3, 2))

    data['Bwd Packet Length Max'] = gen_feature((6, 1.5), (4, 2))
    data['Bwd Packet Length Min'] = np.random.exponential(15, n_samples)
    data[' Bwd Packet Length Mean'] = gen_feature((5, 1), (3.5, 1.5))
    data[' Bwd Packet Length Std'] = gen_feature((4, 1.5), (3, 2))

    data['Flow Bytes/s'] = np.where(is_dos,
                                     np.random.lognormal(12, 2, n_samples),
                                     np.random.lognormal(9, 2.5, n_samples))
    data[' Flow Packets/s'] = np.where(is_dos,
                                        np.random.lognormal(6, 1.5, n_samples),
                                        np.random.lognormal(3, 2, n_samples))

    data[' Flow IAT Mean'] = gen_feature((10, 2), (7, 3))
    data[' Flow IAT Std'] = gen_feature((9, 2.5), (6, 3))
    data[' Flow IAT Max'] = gen_feature((12, 2), (9, 3))
    data[' Flow IAT Min'] = gen_feature((5, 3), (3, 3))

    data['Fwd IAT Total'] = gen_feature((11, 2), (8, 3))
    data[' Fwd IAT Mean'] = gen_feature((9, 2), (6, 3))
    data[' Fwd IAT Std'] = gen_feature((8, 2.5), (5, 3))
    data[' Fwd IAT Max'] = gen_feature((11, 2), (8, 3))
    data[' Fwd IAT Min'] = gen_feature((5, 3), (3, 3))

    data['Bwd IAT Total'] = gen_feature((10, 2.5), (7, 3))
    data[' Bwd IAT Mean'] = gen_feature((9, 2), (6, 3))
    data[' Bwd IAT Std'] = gen_feature((8, 2.5), (5, 3))
    data[' Bwd IAT Max'] = gen_feature((10, 2.5), (7, 3))
    data[' Bwd IAT Min'] = gen_feature((4, 3), (2, 3))

    # Flag counts
    data[' Fwd PSH Flags'] = np.where(is_web, np.random.binomial(1, 0.8, n_samples),
                                       np.random.binomial(1, 0.3, n_samples))
    data[' Bwd PSH Flags'] = np.random.binomial(1, 0.2, n_samples)
    data[' Fwd URG Flags'] = np.random.binomial(1, 0.01, n_samples)
    data[' Bwd URG Flags'] = np.random.binomial(1, 0.005, n_samples)

    data[' FIN Flag Count'] = np.random.poisson(0.5, n_samples)
    data[' SYN Flag Count'] = np.where(is_scan, np.random.poisson(5, n_samples),
                                        np.random.poisson(1, n_samples))
    data[' RST Flag Count'] = np.where(is_attack, np.random.poisson(1.5, n_samples),
                                        np.random.poisson(0.3, n_samples))
    data[' PSH Flag Count'] = np.random.poisson(2, n_samples)
    data[' ACK Flag Count'] = np.random.poisson(5, n_samples)
    data[' URG Flag Count'] = np.random.poisson(0.01, n_samples)
    data[' CWE Flag Count'] = np.random.binomial(1, 0.001, n_samples)
    data[' ECE Flag Count'] = np.random.binomial(1, 0.001, n_samples)

    # Header lengths
    data[' Fwd Header Length'] = np.random.randint(20, 120, n_samples)
    data[' Bwd Header Length'] = np.random.randint(20, 100, n_samples)
    data['Fwd Packets/s'] = data[' Total Fwd Packets'] / np.maximum(data[' Flow Duration'] / 1e6, 0.001)
    data[' Bwd Packets/s'] = data[' Total Backward Packets'] / np.maximum(data[' Flow Duration'] / 1e6, 0.001)

    data[' Min Packet Length'] = np.random.exponential(10, n_samples)
    data[' Max Packet Length'] = gen_feature((7, 1), (6, 2))
    data[' Packet Length Mean'] = gen_feature((5, 1), (4, 1.5))
    data[' Packet Length Std'] = gen_feature((4, 1.5), (3, 2))
    data[' Packet Length Variance'] = data[' Packet Length Std'] ** 2

    data['Down/Up Ratio'] = np.where(data[' Total Fwd Packets'] > 0,
                                      data[' Total Backward Packets'] / data[' Total Fwd Packets'], 0)
    data[' Average Packet Size'] = gen_feature((5, 1), (4, 1.5))
    data[' Avg Fwd Segment Size'] = data[' Fwd Packet Length Mean']
    data[' Avg Bwd Segment Size'] = data[' Bwd Packet Length Mean']

    data['Fwd Avg Bytes/Bulk'] = np.random.exponential(100, n_samples)
    data[' Fwd Avg Packets/Bulk'] = np.random.exponential(1, n_samples)
    data[' Fwd Avg Bulk Rate'] = np.random.exponential(1000, n_samples)
    data[' Bwd Avg Bytes/Bulk'] = np.random.exponential(80, n_samples)
    data[' Bwd Avg Packets/Bulk'] = np.random.exponential(1, n_samples)
    data['Bwd Avg Bulk Rate'] = np.random.exponential(800, n_samples)

    # Subflow features
    data['Subflow Fwd Packets'] = data[' Total Fwd Packets']
    data[' Subflow Fwd Bytes'] = data['Total Length of Fwd Packets']
    data[' Subflow Bwd Packets'] = data[' Total Backward Packets']
    data[' Subflow Bwd Bytes'] = data[' Total Length of Bwd Packets']

    # Init window sizes
    data['Init_Win_bytes_forward'] = np.where(is_attack,
                                               np.random.randint(0, 32768, n_samples),
                                               np.random.randint(8000, 65535, n_samples))
    data[' Init_Win_bytes_backward'] = np.random.randint(0, 65535, n_samples)

    data[' act_data_pkt_fwd'] = np.random.poisson(3, n_samples)
    data[' min_seg_size_forward'] = np.random.randint(0, 60, n_samples)

    data['Active Mean'] = gen_feature((8, 2), (5, 3))
    data[' Active Std'] = gen_feature((7, 2.5), (4, 3))
    data[' Active Max'] = gen_feature((10, 2), (7, 3))
    data[' Active Min'] = gen_feature((5, 3), (3, 3))

    data['Idle Mean'] = gen_feature((12, 2), (10, 3))
    data[' Idle Std'] = gen_feature((11, 2.5), (9, 3))
    data[' Idle Max'] = gen_feature((14, 2), (12, 3))
    data[' Idle Min'] = gen_feature((8, 3), (6, 3))

    # Add some missing and infinite values for realism
    data['Flow Bytes/s'] = data['Flow Bytes/s'].astype(float)
    inf_indices = np.random.choice(n_samples, size=int(n_samples * 0.002), replace=False)
    data['Flow Bytes/s'][inf_indices] = np.inf
    nan_indices = np.random.choice(n_samples, size=int(n_samples * 0.005), replace=False)
    data[' Flow Packets/s'] = data[' Flow Packets/s'].astype(float)
    data[' Flow Packets/s'][nan_indices] = np.nan

    # Label column
    data[' Label'] = labels

    df = pd.DataFrame(data)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'CIC-IDS2017-Sample.csv')
    df.to_csv(output_path, index=False)

    print(f"{'='*60}")
    print(f"  Sample CIC-IDS2017-Style Dataset Generated")
    print(f"{'='*60}")
    print(f"  Output: {output_path}")
    print(f"  Rows:   {len(df):,}")
    print(f"  Cols:   {len(df.columns)}")
    print(f"  Size:   {os.path.getsize(output_path) / (1024*1024):.1f} MB")
    print(f"")
    print(f"  Class distribution:")
    for cls, count in df[' Label'].value_counts().items():
        pct = count / len(df) * 100
        print(f"    {cls:30s} {count:6d}  ({pct:.1f}%)")
    print(f"")
    print(f"  Missing values:  {df.isna().sum().sum()}")
    print(f"  Infinite values: {np.isinf(df.select_dtypes(include=[np.number])).sum().sum()}")
    print(f"{'='*60}")
    print(f"")
    print(f"  Upload this file at http://localhost:5000/dataset")
    print(f"  Target column:    ' Label'")
    print(f"  Timestamp column: ' Timestamp'")
    print(f"{'='*60}")

    return df


if __name__ == '__main__':
    generate_sample_dataset(n_samples=10000)
