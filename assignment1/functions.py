from apyori import apriori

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


def get_association_rules(data, min_support, min_confidence):
    transactions = []
    for index, row in data.iterrows():
        transaction = [str(row[column]) for column in data.columns] # convert data to string to send it to apriori algorithm 
        transactions.append(transaction)

    rules = list(apriori(transactions, min_support=min_support, min_confidence=min_confidence))

    formatted_rules = []
    for rule in rules: # for every rule, split to parts
        total_rule = ", ".join(str(item) for item in rule.items if item) # whole rule
        support = rule.support # support
        confidence = rule.ordered_statistics[0].confidence # confidence
        print('\n')
        print(f'{{{total_rule}}} with Support {support}:')
        count = 0
        for value in rule.ordered_statistics:
            consequence_contains_gender = any(item in ["Female", "Male"] for item in value.items_add) # Female and Male in the consequence of the rule
            if consequence_contains_gender: # only then
                count += 1
                base = ", ".join(str(item) for item in value.items_base) # antecedent
                add = ", ".join(str(item) for item in value.items_add) # consequent
                confidence = value.confidence

                formatted_rule = f'\t-> {{{base}}}: {{{add}}} with Confidence: {confidence:.3f}'
                print(formatted_rule)
                formatted_rules.append(formatted_rule)

        if count == 0:
            print("This rule doesn't have 'Female' or 'Male' in its consequence!")
    return formatted_rules