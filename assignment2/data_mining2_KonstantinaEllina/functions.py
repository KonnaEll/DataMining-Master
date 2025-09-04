from apyori import apriori
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

def read_config(file_path): # read configuration file 
    config = {}
    with open(file_path, 'r') as file:
        for line in file:
            key, value = line.strip().split('=')
            config[key.strip()] = value.strip()
    return config

def categorize_age(age): # age categorization
    if age >= 18 and age <= 25:
        return '18-25'
    elif age >= 26 and age <= 35:
        return '26-35'
    elif age >= 36 and age <= 45:
        return '36-45'
    elif age >= 46 and age <= 55:
        return '46-55'
    elif age >= 56 and age <= 65:
        return '56-65'
    else:
        return '65+'

def categorize_workinghours(workinghours): # working hours organization
    if workinghours >= 1 and workinghours <= 29:
        return '1-29 working hours'
    elif workinghours >= 30 and workinghours <= 40:
        return '30-40 working hours'
    elif workinghours >= 41 and workinghours <= 50:
        return '41-50 working hours'
    else:
        return '51-99 working hours'

def categorize_education(education): # education categorization
    if education == 1:
        return 'No education'
    elif education >= 2 and education <= 3:
        return 'Nursery-Kindergarden'
    elif education >= 4 and education <= 9:
        return 'Primary school'
    elif education >= 10 and education <= 15:
        return 'Middle-High school'
    elif education >= 16 and education <= 17:
        return 'School diploma-GED'
    elif education >= 18 and education <= 19:
        return 'College'
    elif education >= 20 and education <= 21:
        return "Bachelor's degree"
    elif education >= 22 and education <= 23:
        return "Master's degree"
    else:
        return 'PHD'


def categorize_english(english): # english speaking categorization
    if english == 0:
        return 'Native English speaker'
    elif english == 1:
        return 'Very well'
    elif english == 2:
        return 'Well'
    elif english == 3:
        return 'Not well'
    elif english == 4:
        return 'Not at all'


def encode(file):
    # choose the columns that contain categorical variables and use encoder to them for both datasets
    encoder = LabelEncoder()
    for i in file.select_dtypes(include=['category', 'object']).columns: 
        file[i] = encoder.fit_transform(file[i])
    return file


def split_data(file): # train test split here
    X = file.drop(['income', 'sex'], axis=1)
    y = file['income']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, file['sex']


def conf_matrix(X_test, y_test, predictions, sex_column, cl):
    # calculate disparate impact and TPR for males and females to check fairness in the models
    male_mask = sex_column == 1
    female_mask = sex_column == 0
    cm_male = confusion_matrix(y_test[male_mask], predictions[male_mask], labels=[0, 1])
    TP_male = cm_male[1, 1]
    FN_male = cm_male[1, 0]
    TPR_male = TP_male / (TP_male + FN_male) if (TP_male + FN_male) > 0 else 0

    # calculate confusion matrix for females
    cm_female = confusion_matrix(y_test[female_mask], predictions[female_mask], labels=[0, 1])
    TP_female = cm_female[1, 1]
    FN_female = cm_female[1, 0]
    TPR_female = TP_female / (TP_female + FN_female) if (TP_female + FN_female) > 0 else 0

    disparate_impact = min(TPR_male / TPR_female, TPR_female / TPR_male)
    print(f"{cl}, Disparate Impact (should be close to 1): {disparate_impact}")
    print(f"{cl}, True Positive Rate - Males: {TPR_male}, Females: {TPR_female}")
    return disparate_impact

def feature_importance(classifier, X):
    # find the important features to use them as a different dataset also
    importances = classifier.feature_importances_
    feature_names = X.columns
    feature_importance_dict = dict(zip(feature_names, importances))

    # sort the dictionary by values in descending order
    sorted_feature_importance = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)

    print("Sorted Feature Importances:")
    for feature, importance in sorted_feature_importance:
        print(f"{feature}: {importance}")


def hyper_tuning(X_train, y_train):
    # find best hyperparameters for models
    param_grid = {
        'n_estimators': [10, 50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf = RandomForestClassifier(random_state=42)
    rf_cv = GridSearchCV(rf, param_grid, cv=5)
    rf_cv.fit(X_train, y_train)

    best_params = rf_cv.best_params_

    best_n_estimators = best_params['n_estimators']
    best_max_depth = best_params['max_depth']
    best_min_samples_split = best_params['min_samples_split']
    best_min_samples_leaf = best_params['min_samples_leaf']

    param_grid = {
        'hidden_layer_sizes': [(50,), (100,), (50,50), (100,50)],
        'activation': ['tanh', 'relu'],
        'solver': ['sgd', 'adam'],
        'alpha': [0.0001, 0.05],
        'learning_rate': ['constant', 'adaptive'],
    }
    
    mlp = MLPClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=mlp, param_grid=param_grid, n_jobs=-1, cv=3, scoring='accuracy')
    grid_search.fit(X_train, y_train)

    best_MLP_params = grid_search.best_params_
    best_hidden_layer_sizes = best_MLP_params['hidden_layer_sizes']
    best_activation = best_MLP_params['activation']
    best_solver = best_MLP_params['solver']
    best_alpha = best_MLP_params['alpha']
    best_learning_rate = best_MLP_params['learning_rate']

    return best_n_estimators, best_max_depth, best_min_samples_split, best_min_samples_leaf, best_hidden_layer_sizes, best_activation, best_solver, best_alpha, best_learning_rate


def evaluate_models(files, classifiers):
    best_model = None
    best_score = 0
    best_fairness = float('inf')
    model_details = {}
    for file_index, file in enumerate(files): # for each file
        X_train, X_test, y_train, y_test, sex_column = split_data(file)
        if file_index == 0:
            print("Calculating hyperparameters tuning...")
            best_n_estimators, best_max_depth, best_min_samples_split, best_min_samples_leaf, best_hidden_layer_sizes, best_activation, best_solver, best_alpha, best_learning_rate = hyper_tuning(X_train, y_train)
        for cl in classifiers: # for each classifier
            if cl == 'RandomForest':
                classifier = RandomForestClassifier(
                    random_state=42,
                    max_depth=best_max_depth, 
                    min_samples_leaf=best_min_samples_leaf, 
                    min_samples_split=best_min_samples_split, 
                    n_estimators=best_n_estimators)
            else:
                classifier = MLPClassifier(
                    random_state=42, 
                    hidden_layer_sizes=best_hidden_layer_sizes, 
                    activation=best_activation, 
                    solver=best_solver, 
                    alpha=best_alpha, 
                    learning_rate=best_learning_rate,
                    max_iter=300)
            classifier.fit(X_train, y_train)
            predictions = classifier.predict(X_test)
            predict_proba = classifier.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, predictions)
            roc_auc = roc_auc_score(y_test, predict_proba)

            print(f"Dataset {file_index + 1}, Using {cl}")
            print(f"Accuracy: {accuracy:.4f}, ROC AUC: {roc_auc:.4f}")

            disparate_impact = conf_matrix(X_test, y_test, predictions, sex_column.loc[X_test.index], cl)
            if cl != "MLP" and file_index == 0: # only for not neural networks and for 1st full dataset
                feature_importance(classifier, X_train)
            print("\n")

            # store model performance and fairness
            model_details[(file_index, cl)] = {
                "accuracy": accuracy,
                "roc_auc": roc_auc,
                "disparate_impact": disparate_impact,
                "model": classifier,
                "file_id": file
            }
    fairness_threshold = 0.95  # models must have a disparate impact close to 1 to be considered fair
    fair_models = {k: v for k, v in model_details.items() if v['disparate_impact'] >= fairness_threshold}
    # select the model with the best performance among the fair models
    for k, v in fair_models.items():
        if v['accuracy'] > best_score:
            best_model = v['model']
            best_score = v['accuracy']
            best_fairness = v['disparate_impact']
            best_cl = k[1]
            best_file = v['file_id']

    if best_model:
        print(f"Selected model from Dataset {k[0]+1}, using {best_cl} with accuracy: {best_score:.4f} and disparate impact: {best_fairness:.4f}")
    else:
        print("No model met the fairness threshold.")

    return best_model, best_file