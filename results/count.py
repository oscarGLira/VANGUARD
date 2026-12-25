import pandas as pd

# Load the CSV file
df = pd.read_csv("llmdata_final.csv")

# Select the first 90 rows
df_subset = df.iloc[:90]

# Count occurrences of each class in the 'Type' column
type_counts = df_subset['Type'].value_counts().to_dict()

# Print the result
print(type_counts)
