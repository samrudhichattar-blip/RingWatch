# RingWatch — Real dataset track (Elliptic++)

This folder is an additional path alongside the original synthetic demo. It does **not** replace or delete the existing code.

## Dataset

Use the Elliptic++ dataset published by the dataset authors:
- Official repository: https://github.com/git-disl/EllipticPlusPlus
- Dataset download link (linked by the authors): https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l?usp=sharing

For our first pass, use the **Actors Dataset** files:
- `wallets_features.csv`
- `wallets_classes.csv`
- `AddrAddr_edgelist.csv`

The authors describe this dataset as blockchain wallet addresses and their interactions. It includes illicit, licit, and unknown labels; it does not label every coordinated fraud ring. We must describe our project as detecting suspicious/illicit wallet patterns, not claim that every flagged connected component is a proven fraud ring.

## Where to put the files

Download/extract the dataset from the authors' link. Copy the three CSVs into either of these layouts:

```text
data/real_elliptic/raw/Actors Dataset/wallets_features.csv
data/real_elliptic/raw/Actors Dataset/wallets_classes.csv
data/real_elliptic/raw/Actors Dataset/AddrAddr_edgelist.csv
```

or put all three directly inside `data/real_elliptic/raw/`.

Do not upload the dataset CSVs to GitHub unless you have checked the dataset terms and repository size. Keep the raw data local and add it to `.gitignore`.

## First command: inspect, don't train yet

From the project root (the folder containing `backend`, `data`, and `requirements.txt`):

```powershell
python data/real_elliptic/inspect_dataset.py
```

This prints shapes, column names, small previews, and class counts. It does not modify the dataset or train a model. We intentionally inspect the real schema before writing data-cleaning/model code, instead of guessing column names.
