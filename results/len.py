import pandas as pd

# Try to read the dataset from the CSV file with error handling for bad lines, and specify tab delimiter
try:
    df = pd.read_csv('llmdata.csv', delimiter='\t', on_bad_lines='skip', quotechar='"')
except Exception as e:
    print(f"Error reading the CSV file: {e}")
    exit(1)

# Check the first few rows of the dataframe to ensure it's loaded properly
print("First few rows of the dataset:")
print(df.head())

# Calculate the translation_len (length of 'Requirement Steps') and configuration_len (length of 'LLM Configuration Answer')
# Ensure that the columns exist before applying len()
if 'Requirement Steps' in df.columns and 'LLM Configuration Answer' in df.columns:
    df['translation_len'] = df['Requirement Steps'].apply(len)
    df['configuration_len'] = df['LLM Configuration Answer'].apply(len)
else:
    print("Required columns ('Requirement Steps' or 'LLM Configuration Answer') are missing.")
    exit(1)

# Save the updated dataset with new columns into a new CSV file
df.to_csv('llmdata_with_lengths.csv', index=False)

# Print out the updated dataframe to verify
print("Updated dataset with calculated lengths:")
print(df[['Requirement', 'translation_len', 'configuration_len']].head())
