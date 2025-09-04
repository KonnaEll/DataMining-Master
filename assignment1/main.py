import pandas as pd
import numpy as np
from apyori import apriori
from functions import read_config, categorize_age, categorize_workinghours, categorize_education, categorize_english, get_association_rules
import matplotlib.pyplot as plt


                    #################### PREPROCESSING ###################
# read input file
config = read_config('config.txt')
info_file = pd.read_excel(config['read_file'], engine='openpyxl') # read info file from configuration file

# go through the dataset and fill some values
for index, row in info_file.iterrows():
    if row['sex'] == "Male": # males cannot give birth (at least yet:) )
        info_file.at[index, 'gave birth this year'] = 'No'
    # we assume that the rest of the females cannot give birth because they are on menopause(min age=51 of empty cells)
    if pd.isna(row['gave birth this year']) and row['sex'] == "Female":
        info_file.at[index, 'gave birth this year'] = 'No'
    if pd.isna(row['ability to speak english']): # the empty cells in this column are assumed as native speakers
        info_file.at[index, 'ability to speak english'] = 0

# categorization of age, working hours and education
info_file['age'] = info_file['age'].apply(categorize_age)
info_file['workinghours'] = info_file['workinghours'].apply(categorize_workinghours)
info_file['education'] = info_file['education'].apply(categorize_education)
info_file['ability to speak english'] = info_file['ability to speak english'].apply(categorize_english)

# save new info file with the new features
info_file.to_csv(config['output_file'], index=False)


                    ################### APRIORI ####################
# ranges for minimum support and minimum confidence
min_support_range = [0.1, 0.2, 0.3, 0.4, 0.5]
min_confidence_range = [0.5, 0.6, 0.7, 0.8, 0.9]

rules_list = []
support_confidence_list = []

for min_support in min_support_range: # for all cases of support and confidence
    for min_confidence in min_confidence_range:
        # run apriori
        results = list(apriori(info_file.astype(str).values, min_support=min_support, min_confidence=min_confidence))

        rules = len(results) # count rules
        rules_list.append(rules) # put them in rules_list

        # Record support and confidence values for visualization
        support_confidence_list.append((min_support, min_confidence)) # keep all support and confidence thresholds

        print(f"Min Support: {min_support}, Min Confidence: {min_confidence}, Num Rules: {rules}")

# visualize a plot that shows the changes in rules number depending on support and confidence threshold change
support_levels = [pair[0] for pair in support_confidence_list]
confidence_levels = [pair[1] for pair in support_confidence_list]
plt.figure(figsize=(10, 6))
plt.scatter(support_levels, confidence_levels, s=rules_list, c=rules_list, cmap='viridis', alpha=0.75)
plt.colorbar(label='Number of Rules')
plt.xlabel('Minimum Support')
plt.ylabel('Minimum Confidence')
plt.title('Number of Rules vs Minimum Support and Confidence')
plt.grid(True)
plt.show()


                ###################### ARPIORI TO MALES AND FEMALES ######################
# distinguish males and females to check associations
male_data = info_file[info_file['sex'] == 'Male']
female_data = info_file[info_file['sex'] == 'Female']

# call "get_association_rules" for males and females and check the results for each of them with their confidence and support
print("\nMale rules")
male_rules = get_association_rules(male_data, float(config['min_support']), float(config['min_confidence']))
print("\nFemale rules")
female_rules = get_association_rules(female_data, float(config['min_support']), float(config['min_confidence']))

