import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv"
PATH = os.path.join(os.path.dirname(__file__), "..", "data", "german.csv")

COLS = ['checking_status', 'duration', 'credit_history', 'purpose', 'credit_amount',
        'savings', 'employment', 'installment_rate', 'personal_status', 'other_debtors',
        'residence_since', 'property', 'age', 'other_installments', 'housing',
        'existing_credits', 'job', 'people_liable', 'telephone', 'foreign_worker', 'target']

NUM = ['duration', 'credit_amount', 'installment_rate', 'residence_since', 'age',
       'existing_credits', 'people_liable']

# что клиент может менять сам
ACTIONABLE = ['checking_status', 'duration', 'credit_amount', 'purpose', 'savings', 'installment_rate']
IMMUTABLE = ['age', 'personal_status', 'foreign_worker']


def load():
    if not os.path.exists(PATH):
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    d = pd.read_csv(PATH, header=None, names=COLS)
    y = (d['target'] == 2).astype(int)  # 1 = bad
    X = d.drop(columns='target')
    return X, y


def cat_cols(X):
    return [c for c in X.columns if c not in NUM]


def split(X, y, seed=0):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def sex(X):
    # в german.data пол есть только внутри personal_status, женщины = A92
    return np.where(X['personal_status'] == 'A92', 'f', 'm')


def young(X):
    return (X['age'] < 25).values
