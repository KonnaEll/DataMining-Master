import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier  # Example classifier, replace with your model


def read_config(file_path): # read configuration file 
    config = {}
    with open(file_path, 'r') as file:
        for line in file:
            key, value = line.strip().split('=')
            config[key.strip()] = value.strip()
    return config

def calculate_cosine_similarity(vec1, vec2):
    return cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))

def map_filled_values(value):
    if np.isclose(value, -0.76193685):
        return 4
    elif np.isclose(value, 0.39242612):
        return 3
    elif np.isclose(value, 1.54678909):
        return 2
    elif np.isclose(value, 2.70115206):
        return 1
    else:
        return None


config = read_config('config.txt')
info_file = pd.read_excel(config['read_file'], engine='openpyxl') # read income file
pd.set_option('display.max_columns', None)  # This will display all columns

categorical_columns = ['workclass', 'marital status', 'occupation', 'sex', 'gave birth this year', 'income']
data_encoded = pd.get_dummies(info_file, columns=categorical_columns)

numerical_columns = ['age', 'education', 'workinghours', 'ability to speak english']  # Assuming 'ability to speak english' is numerical
scaler = StandardScaler()
data_encoded[numerical_columns] = scaler.fit_transform(data_encoded[numerical_columns])

data_encoded_filled = data_encoded.fillna(0)

cos_sim_matrix = cosine_similarity(data_encoded_filled)

for i, row in data_encoded[data_encoded['ability to speak english'].isnull()].iterrows():
    # Find indices of non-missing rows
    non_missing_indices = data_encoded.index[data_encoded['ability to speak english'].notnull()]
    
    # Compute cosine similarity between the current row and all non-missing rows
    similarities = cos_sim_matrix[i, non_missing_indices]
    
    # Find the index of the nearest neighbor with the smallest similarity score
    nearest_neighbor_index = non_missing_indices[np.argmin(similarities)]
    
    # Assign the value of the "ability to speak english" column from the nearest neighbor
    data_encoded.at[i, 'ability to speak english'] = data_encoded.at[nearest_neighbor_index, 'ability to speak english']

data_encoded['ability to speak english'] = data_encoded['ability to speak english'].apply(map_filled_values)


# Assuming your features are stored in X and target labels in y
X = data_encoded.drop(columns=['ability to speak english'])
y = data_encoded['ability to speak english']

# Split the data into training and testing sets (you can adjust test_size and random_state as needed)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize your classifier (replace RandomForestClassifier with your model)
classifier = RandomForestClassifier()

# Train the classifier on the training data
classifier.fit(X_train, y_train)

# Predict labels for the test data
y_pred = classifier.predict(X_test)

# Evaluate the performance on the test set
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("Performance on test set:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

# Perform cross-validation (adjust cv as needed)
cv_scores = cross_val_score(classifier, X, y, cv=5, scoring='accuracy')

print("\nCross-validated accuracy scores:")
print(cv_scores)
print("Mean CV accuracy:", cv_scores.mean())




# print(data_encoded.head())