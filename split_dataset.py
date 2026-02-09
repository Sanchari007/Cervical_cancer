import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
INPUT_CSV = "data/Herlev/metadata.csv"
TRAIN_CSV = "data/Herlev/train.csv"
VAL_CSV = "data/Herlev/val.csv"
TEST_CSV = "data/Herlev/test.csv"

# Reproducibility
SEED = 42

# Load metadata
df = pd.read_csv(INPUT_CSV)

# First split: train (70%) and temp (30%)
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=SEED
)

# Second split: val (15%) and test (15%)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=SEED
)

# Save
train_df.to_csv(TRAIN_CSV, index=False)
val_df.to_csv(VAL_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

print("Dataset split complete:")
print(f"Train: {len(train_df)}")
print(f"Val:   {len(val_df)}")
print(f"Test:  {len(test_df)}")
