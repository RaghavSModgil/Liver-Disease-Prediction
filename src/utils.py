import pandas as pd
import numpy as np

def load_ilpd_csv(path: str) -> pd.DataFrame:
    """
    Loads ILPD dataset from CSV and normalizes column names.
    Accepts common variants of the file and column names.
    """
    df = pd.read_csv(path)

    # Normalize columns to a consistent set
    rename_map = {
        'Age': 'Age',
        'Gender': 'Gender',
        'Total_Bilirubin': 'Total_Bilirubin',
        'Direct_Bilirubin': 'Direct_Bilirubin',
        'Alkaline_Phosphotase': 'Alkaline_Phosphotase',
        'Alamine_Aminotransferase': 'Alamine_Aminotransferase',  # fix trailing space
        'Aspartate_Aminotransferase': 'Aspartate_Aminotransferase',
        'Total_Proteins': 'Total_Proteins',  # fix spelling
        'Albumin': 'Albumin',
        'Albumin_and_Globulin_Ratio': 'Albumin_and_Globulin_Ratio',
        'Result': 'Dataset',  # unify target column name
        # common alternate spellings
        'Alkaline_Phosphatase': 'Alkaline_Phosphotase',
        'A/G Ratio': 'Albumin_and_Globulin_Ratio',
        'Total Proteins': 'Total_Proteins',
        'Direct Bilirubin': 'Direct_Bilirubin',
        'Total Bilirubin': 'Total_Bilirubin',
        'Aspartate Aminotransferase': 'Aspartate_Aminotransferase',
        'Alamine Aminotransferase': 'Alamine_Aminotransferase',
        'Albumin and Globulin Ratio': 'Albumin_and_Globulin_Ratio',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    expected = [
        'Age','Gender','Total_Bilirubin','Direct_Bilirubin','Alkaline_Phosphotase',
        'Alamine_Aminotransferase','Aspartate_Aminotransferase','Total_Proteins',
        'Albumin','Albumin_and_Globulin_Ratio','Dataset'
    ]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    return df

def map_target(y: pd.Series) -> pd.Series:
    """
    The ILPD 'Dataset' column uses 1 for liver disease, 2 for healthy.
    Convert to binary: 1 -> 1 (positive), 2 -> 0 (negative).
    """
    mapped = y.replace({1:1, 2:0})
    if not set(mapped.unique()).issubset({0,1}):
        raise ValueError("Target column contains unexpected values; expected only 1 and 2.")
    return mapped

def make_single_input_dict(
    Age:int, Gender:str, Total_Bilirubin:float, Direct_Bilirubin:float,
    Alkaline_Phosphotase:float, Alamine_Aminotransferase:float,
    Aspartate_Aminotransferase:float, Total_Proteins:float, Albumin:float,
    Albumin_and_Globulin_Ratio:float
):
    return {
        'Age': Age,
        'Gender': Gender,
        'Total_Bilirubin': Total_Bilirubin,
        'Direct_Bilirubin': Direct_Bilirubin,
        'Alkaline_Phosphotase': Alkaline_Phosphotase,
        'Alamine_Aminotransferase': Alamine_Aminotransferase,
        'Aspartate_Aminotransferase': Aspartate_Aminotransferase,
        'Total_Proteins': Total_Proteins,
        'Albumin': Albumin,
        'Albumin_and_Globulin_Ratio': Albumin_and_Globulin_Ratio,
    }
