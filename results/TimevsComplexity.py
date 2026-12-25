import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set text size for the plot
plt.rc('font', size=24)

# Load the dataset
filename = "llmdata_final.csv"
df = pd.read_csv(filename)

# Print the first few rows of the dataset
print("First few rows of the dataset:")
print(df.head())

# Ensure we only use the first 90 values of the dataset
df = df.head(90)

# Print column names to check if they are loaded correctly
print("\nColumns in the dataset:")
print(df.columns)

# Check for missing values in the dataset
print("\nMissing values in the dataset:")
print(df.isna().sum())

# Reassign misclassified class type 5 as class 3 (if 'Type' column exists)
if 'Type' in df.columns:
    df.loc[df['Type'] == 5, 'Type'] = 3
else:
    print("Warning: 'Type' column is missing or has a different name!")

# Calculate total time for translation and configuration (convert to minutes)
df['total_duration_time'] = (df['Translation Time'] + df['Configuration Time']) / 60
df['total_len'] = df['translation_len'] + df['configuration_len']

# Normalize translation lengths
df['normalized_translation_len'] = (df['translation_len'] - df['translation_len'].min()) / (df['translation_len'].max() - df['translation_len'].min())
df['normalized_translation_eval_count'] = (df['Steps Time'] - df['Steps Time'].min()) / (df['Steps Time'].max() - df['Steps Time'].min())  # Replaced eval_count_translation with 'Steps Time'
df['normalized_configuration_len'] = (df['configuration_len'] - df['configuration_len'].min()) / (df['configuration_len'].max() - df['configuration_len'].min())
df['normalized_configuration_eval_count'] = (df['Type time'] - df['Type time'].min()) / (df['Type time'].max() - df['Type time'].min())  # Replaced eval_count_configuration with 'Type time'
df['normalized_total_len'] = (df['total_len'] - df['total_len'].min()) / (df['total_len'].max() - df['total_len'].min())
df['normalized_total_eval_count'] = (df['total_duration_time'] - df['total_duration_time'].min()) / (df['total_duration_time'].max() - df['total_duration_time'].min())

# Calculate composite score
df['composite_translation_score'] = (df['normalized_translation_len'] + df['normalized_translation_eval_count']) / 2
df['composite_configuration_score'] = (df['normalized_configuration_len'] + df['normalized_configuration_eval_count']) / 2
df['composite_total_score'] = (df['normalized_total_len'] + df['normalized_total_eval_count']) / 2

# Sort the DataFrame based on 'total_duration_time'
df = df.sort_values(by='total_duration_time')

# Print statistical summaries to ensure data is reasonable
print("\nStatistical summary of composite scores and total_duration_time:")
print(df[['composite_total_score', 'total_duration_time']].describe())

# Define the categories
categories = df['Type'].unique()
print("\nUnique categories in the 'Type' column:")
print(categories)

# Ensure we only have 4 categories (CP, RP, ACL, TN)
categories = categories[categories != 0]  # Remove category 0 if present
if len(categories) > 4:
    categories = categories[:4]  # Keep only the first 4 categories

# Create a dictionary to map category numbers to names
category_names = {1: 'CP', 2: 'RP', 3: 'ACL', 4: 'TN'}

# Print category names
print("\nCategory names mapping:")
print(category_names)

# Define colors for each category
colors = {1: 'blue', 2: 'orange', 3: 'red', 4: 'green'}

# Print the color mapping
print("\nColor mapping for categories:")
print(colors)

# Create scatter plot with Seaborn
plt.figure(figsize=(10, 6))
for category in categories:
    df_category = df[df['Type'] == category]
    print(f"\nPlotting category {category_names.get(category, category)} with {len(df_category)} entries.")
    sns.scatterplot(data=df_category, x='composite_total_score', y='total_duration_time', color=colors.get(category, 'grey'), alpha=0.8, label=f'{category_names.get(category, category)}')

# Set labels and title
plt.xlabel('Complexity (0: low, 1: high)')
plt.ylabel('Total Time (Minutes)')  # Ensure y-axis is correctly labeled

# Show plot
plt.legend(loc='lower right', title='Type', fontsize=18)
plt.tight_layout()
plt.show()
