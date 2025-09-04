import pandas as pd
import numpy as np_
from functions import read_config, categorize_age, categorize_workinghours, categorize_education, categorize_english, encode, evaluate_models
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # Ignore convergence warnings during the loop

# Prepare datasets
config = read_config('config.txt')
info_file = pd.read_excel(config['read_file'], engine='openpyxl')
test_file = pd.read_excel(config['test_file'], engine='openpyxl')

# Data preprocessing
for index, row in info_file.iterrows():
    if row['sex'] == "Male":
        info_file.at[index, 'gave birth this year'] = 'No'
    elif pd.isna(row['gave birth this year']) and row['sex'] == "Female":
        info_file.at[index, 'gave birth this year'] = 'No'
    if pd.isna(row['ability to speak english']):
        info_file.at[index, 'ability to speak english'] = 0

info_file['age'] = info_file['age'].apply(categorize_age)
info_file['workinghours'] = info_file['workinghours'].apply(categorize_workinghours)
info_file['education'] = info_file['education'].apply(categorize_education)
info_file['ability to speak english'] = info_file['ability to speak english'].apply(categorize_english)

# Apply the same preprocessing to test file
for index, row in test_file.iterrows():
    if pd.isna(row['sex']):
        continue  # Assuming all necessary data is present, handle missing values accordingly
    if row['sex'] == "Male":
        test_file.at[index, 'gave birth this year'] = 'No'
    elif pd.isna(test_file.at[index, 'gave birth this year']) and row['sex'] == "Female":
        test_file.at[index, 'gave birth this year'] = 'No'
    if pd.isna(row['ability to speak english']):
        test_file.at[index, 'ability to speak english'] = 0

test_file['age'] = test_file['age'].apply(categorize_age)
test_file['workinghours'] = test_file['workinghours'].apply(categorize_workinghours)
test_file['education'] = test_file['education'].apply(categorize_education)
test_file['ability to speak english'] = test_file['ability to speak english'].apply(categorize_english)

# Create feature sets
frequent_info_file = info_file[['marital status', 'workinghours', 'ability to speak english', 'gave birth this year', 'sex', 'income']].copy()
selected_info_file = info_file[['age', 'education', 'workinghours', 'occupation', 'marital status', 'sex', 'income']].copy()
less_selected_info_file = info_file[['age', 'education', 'workinghours', 'occupation', 'sex', 'income']].copy()

# Encode datasets
info_file = encode(info_file)
frequent_info_file = encode(frequent_info_file)
selected_info_file = encode(selected_info_file)
less_selected_info_file = encode(less_selected_info_file)
test_file = encode(test_file)
frequent_info_file['income'] = frequent_info_file['income'].astype(int)
selected_info_file['income'] = selected_info_file['income'].astype(int)
less_selected_info_file['income'] = less_selected_info_file['income'].astype(int)

# Evaluate models
files = [info_file, frequent_info_file, selected_info_file, less_selected_info_file]
classifiers = ['RandomForest', 'MLP']
best_classifier, best_file = evaluate_models(files, classifiers)

test_file = test_file.reindex(columns=best_file.columns)
test_file = test_file.drop(columns='income')

# testing
X_test = test_file.drop(['sex'], axis=1)
predictions = best_classifier.predict(X_test)
approved_count = sum(predictions)
print(f"Number of loans predicted to be approved: {approved_count}")