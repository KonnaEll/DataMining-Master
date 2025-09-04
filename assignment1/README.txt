
The code for the assignment is in main.py file. There are a configuration file 'config.txt' and a 'functions.py' file
which contain data names and functions respectively that are called from main.py.


Task 1: Data Inspection and Preparation

In the data, there are some missing values in the columns 'ability to speak english' and 'gave birth this year'.
For the 'ability to speak english' column, I have filled the empty cells with '0'. The blank cells show that the person
is native English speaker. The use of '0' is needed so that the apriori algorithm doesn't cross empty cells later, but
it also means that they are native English speakers. For the 'gave birth this year' I tried to make a prediction to
the empty cells of the females based on the known cells using the cosine similarity to calculate their score and assigning the 
value of the person with the minimum distance. The result was always 'No', so I checked the age of the females and 
I found out that the minimum age was 51.

min = 100
for index, row in info_file.iterrows():
    if pd.isna(row['gave birth this year']) and row['sex'] == "Female":
        if row['age'] < min:
            min = row['age']
print(f'Minimum age of females with NaN value in "gave birth this year" column: {min}')

(picture "min_age_for_empty_cells")           !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

Since the average age for menopause is 45-55, we can assume that these women are already in menopause, so they didn't
give birth this year and set their cells with 'No'. Also, of course all the males cannot give birth at all, so all
of their cells are also assigned with 'No'.

Then I categorized the 'age', 'workinghours' and 'education' columns. For the 'age' column, I divided the data into 
the young ones from 18-25, then 10-years categories until 65, and last category is 65+ for people that are retired.
For 'workinghours', I checked online and saw some general categories, so I divided the data according to these
categories. For the 'education' column, I tried to make groups of similar grades and degrees. So, the categories are
like "no education", "kindergarden", "primary school", "middle and high school", "school diploma", "college", 
"bachelor", "master", "phd".
I have saved the filled and categorized file in new_info_file.csv.



Task 2: Search for Association Rules

Running apriori with different values of support and confidence gives us different results for the number of rules
and the strength of the associations. For example the results I get from the code are:

(picture "num_rules")    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

As we see, with low minimum support and low minimum confidence, a large number of rules(567) is generated. On the opposite
side, a combination of high minimum support with a stricter confidence results to a small number of rules(15).
In general, we see that as the minimum support increases, the number of rules decreases, even though the confidence is the same. 
This is because higher support thresholds require itemsets to occur more frequently in the dataset, resulting in fewer qualifying itemsets and consequently fewer rules.
On the other hand, a change in confidence doesn't affect that much the number of rules when the mininum support is the same, but there is still some reduction.
Higher confidence thresholds filter out weaker associations, leading to a more selective set of rules with higher confidence levels.
From these results, we can see the trade-off between support and confidence. The stricter the thresholds, the fewer 
but most reliable rules we get, and the more lenient the thresholds, the more rules with various reliabilities we get.

In the graph below, we can see the observations I listed before. We see that the higher the support the less the rules
with the same confidence. But the higher the confidence, the rules are decreasing way less thann before. The confidence
doesn't change that much the amount of rules in general, while support does that a lot.

(picture "plot_rules")    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


