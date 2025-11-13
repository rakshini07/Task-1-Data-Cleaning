# full_titanic_preprocessing.py
# Run: python full_titanic_preprocessing.py
# (Or paste into a Jupyter cell and run cell-by-cell.)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# --------- Utility functions ----------
def load_csv(filename="Titanic-Dataset.csv"):
    try:
        df = pd.read_csv(filename)
        print(f"Loaded '{filename}' ({df.shape[0]} rows, {df.shape[1]} cols).")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filename} — check filename and path.")

def show_basic_info(df):
    print("\n=== SHAPE ===")
    print(df.shape)
    print("\n=== DTYPEs ===")
    print(df.dtypes)
    print("\n=== FIRST 5 ROWS ===")
    print(df.head())
    print("\n=== NUMERIC DESCRIBE ===")
    print(df.describe(include=[np.number]).T)
    print("\n=== MISSING COUNTS ===")
    print(df.isnull().sum())
    print("\n=== MISSING % ===")
    print((df.isnull().mean()*100).sort_values(ascending=False).head(20))

def extract_title(df):
    # Extract title from Name (Mr, Mrs, Miss, etc.)
    if 'Name' in df.columns:
        df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()
        # Group rare titles
        rare_titles = df['Title'].value_counts()[df['Title'].value_counts() < 10].index
        df['Title'] = df['Title'].replace(rare_titles, 'Rare')
    return df

def fill_age(df):
    # Fill Age using median by Pclass and Sex if possible, otherwise global median
    if 'Age' in df.columns:
        df['Age'] = df['Age'].astype(float)
        # Create group medians
        if 'Pclass' in df.columns and 'Sex' in df.columns:
            medians = df.groupby(['Pclass','Sex'])['Age'].median()
            def impute_age(row):
                if pd.isna(row['Age']):
                    try:
                        return medians.loc[row['Pclass'], row['Sex']]
                    except KeyError:
                        return df['Age'].median()
                else:
                    return row['Age']
            df['Age'] = df.apply(impute_age, axis=1)
        else:
            df['Age'].fillna(df['Age'].median(), inplace=True)
    return df

def fill_embarked(df):
    if 'Embarked' in df.columns:
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    return df

def fill_fare(df):
    if 'Fare' in df.columns:
        df['Fare'].fillna(df['Fare'].median(), inplace=True)
    return df

def handle_cabin(df):
    # Very sparse -- we will drop Cabin for simplicity, but you could extract deck letter
    if 'Cabin' in df.columns:
        # Option: extract deck = first letter of cabin, else 'Unknown'
        df['Deck'] = df['Cabin'].astype(str).str[0].replace('n', 'Unknown')
        # But because Cabin is very sparse, drop the raw Cabin column
        df.drop(columns=['Cabin'], inplace=True)
    return df

def drop_unnecessary(df):
    # Drop columns that are not useful for many models (or are high-cardinality text)
    drop_cols = []
    for c in ['Ticket', 'Name', 'PassengerId']:
        if c in df.columns:
            drop_cols.append(c)
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    return df

def encode_features(df):
    # Sex -> binary
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].map({'male':0, 'female':1})
    # Title -> one-hot (if exists)
    if 'Title' in df.columns:
        df = pd.get_dummies(df, columns=['Title'], drop_first=True)
    # Embarked -> one-hot
    if 'Embarked' in df.columns:
        df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
    # Deck -> one-hot if exists
    if 'Deck' in df.columns:
        df = pd.get_dummies(df, columns=['Deck'], drop_first=True)
    return df

def scale_numeric(df, cols_to_scale=None):
    if cols_to_scale is None:
        cols_to_scale = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ['Survived']]
    scaler = StandardScaler()
    if len(cols_to_scale) > 0:
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    return df, scaler

def remove_outliers_iqr(df, cols, factor=1.5):
    # Remove rows with outliers in any of the given cols using IQR rule
    df_clean = df.copy()
    for col in cols:
        if col in df_clean.columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            low = Q1 - factor * IQR
            high = Q3 + factor * IQR
            before = df_clean.shape[0]
            df_clean = df_clean[(df_clean[col] >= low) & (df_clean[col] <= high)]
            after = df_clean.shape[0]
            print(f"Removed outliers from {col}: {before-after} rows removed (if negative, none removed).")
    return df_clean

# --------- Main pipeline ----------
def main():
    # 1. Load
    df = load_csv("Titanic-Dataset.csv")

    # 2. Quick overview
    show_basic_info(df)

    # 3. Feature engineering / small extraction
    df = extract_title(df)

    # 4. Handle missing values
    df = fill_age(df)
    df = fill_embarked(df)
    df = fill_fare(df)
    df = handle_cabin(df)   # will create Deck and drop Cabin
    # Re-check missing after these operations
    print("\nMissing after imputation:\n", df.isnull().sum())

    # 5. Drop unneeded columns
    df = drop_unnecessary(df)

    # 6. Encode categorical variables
    df = encode_features(df)

    # 7. Detect outliers before scaling (visual)
    # Visualize Age and Fare boxplots (if present)
    numeric_for_box = []
    for name in ['Age','Fare']:
        if name in df.columns:
            numeric_for_box.append(name)
            plt.figure(figsize=(6,3))
            sns.boxplot(x=df[name])
            plt.title(f"Boxplot: {name}")
            plt.tight_layout()
            plt.show()

    # 8. Optionally remove outliers using IQR on Age and Fare
    df_no_out = remove_outliers_iqr(df, cols=[c for c in ['Age','Fare'] if c in df.columns], factor=1.5)
    print(f"\nShape before outlier removal: {df.shape}, after: {df_no_out.shape}")
    df = df_no_out

    # 9. Scale numeric features
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ['Survived']]
    df, scaler = scale_numeric(df, cols_to_scale=numeric_cols)
    print("\nScaled numeric columns:", numeric_cols)

    # 10. Final overview
    print("\n=== FINAL SHAPE ===")
    print(df.shape)
    print("\n=== FINAL HEAD ===")
    print(df.head())

    # 11. Save cleaned data
    out_file = "cleaned_titanic.csv"
    df.to_csv(out_file, index=False)
    print(f"\nSaved cleaned dataset to: {out_file}")

if __name__ == "__main__":
    main()
