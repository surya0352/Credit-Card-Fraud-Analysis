"""Load the cleaned data and create the shared train/validation/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .config import CLEAN_CSV, RANDOM_STATE
    from .rules import add_burst_count
except ImportError:
    from config import CLEAN_CSV, RANDOM_STATE
    from rules import add_burst_count


def load_clean(clean_csv=None) -> pd.DataFrame:
    """Load cleaned transactions CSV and attach velocity features."""
    path = clean_csv if clean_csv is not None else CLEAN_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place creditcard.csv in data/raw/ and run "
            "notebooks/01_eda_and_cleaning.py first."
        )
    df = pd.read_csv(path)
    if "hour" not in df:
        df["hour"] = ((df["Time"] // 3600) % 24).astype(int)
    return add_burst_count(df)


def split(df: pd.DataFrame):
    """60% train, 20% validation, 20% test, all stratified on Class."""
    train, temp = train_test_split(
        df, test_size=0.4, stratify=df["Class"], random_state=RANDOM_STATE
    )
    val, test = train_test_split(
        temp, test_size=0.5, stratify=temp["Class"], random_state=RANDOM_STATE
    )
    return train.copy(), val.copy(), test.copy()


def assign_split_labels(df: pd.DataFrame) -> pd.Series:
    """Return a Series mapping each row of `df` to 'train', 'val', or 'test'."""
    train, val, test = split(df)
    labels = pd.Series(index=df.index, dtype="object")
    labels.loc[train.index] = "train"
    labels.loc[val.index] = "val"
    labels.loc[test.index] = "test"
    return labels
