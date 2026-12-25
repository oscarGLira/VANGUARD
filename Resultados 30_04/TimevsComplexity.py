import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set text size for the plot
plt.rc('font', size=24)

# Load the dataset
filename = "llmdata_with_lengths.csv"
df = pd.read_csv(filename)

# Print the first few rows of the dataset
print("First few rows of the dataset:")
print(df.head())

# Print column names to check if they are loaded correctly
print("\nColumns in the dataset:")
print(df.columns.tolist())

# Check for missing values in the dataset
print("\nMissing values in the dataset:")
print(df.isna().sum())

# Calculate total time for translation and configuration (convert to minutes if needed)
# Note: Type time, Steps Time, Configuration Time, Total Time are in seconds
df['total_duration_time'] = df['Total Time'] / 60  # Convert to minutes
df['translation_time_min'] = df['Steps Time'] / 60  # Convert to minutes
df['configuration_time_min'] = df['Configuration Time'] / 60  # Convert to minutes
df['type_time_min'] = df['Type time'] / 60  # Convert to minutes

# Calculate total length
df['total_len'] = df['translation_len'] + df['configuration_len']

# Normalize translation lengths
df['normalized_translation_len'] = (df['translation_len'] - df['translation_len'].min()) / (df['translation_len'].max() - df['translation_len'].min())
df['normalized_translation_eval_count'] = (df['Steps Time'] - df['Steps Time'].min()) / (df['Steps Time'].max() - df['Steps Time'].min())
df['normalized_configuration_len'] = (df['configuration_len'] - df['configuration_len'].min()) / (df['configuration_len'].max() - df['configuration_len'].min())
df['normalized_configuration_eval_count'] = (df['Configuration Time'] - df['Configuration Time'].min()) / (df['Configuration Time'].max() - df['Configuration Time'].min())
df['normalized_total_len'] = (df['total_len'] - df['total_len'].min()) / (df['total_len'].max() - df['total_len'].min())
df['normalized_total_eval_count'] = (df['total_duration_time'] - df['total_duration_time'].min()) / (df['total_duration_time'].max() - df['total_duration_time'].min())

# Alternative normalization methods
df['normalized_total_len_zscore'] = (df['total_len'] - df['total_len'].mean()) / df['total_len'].std()
df['normalized_total_time_zscore'] = (df['total_duration_time'] - df['total_duration_time'].mean()) / df['total_duration_time'].std()

# Calculate composite scores
df['composite_translation_score'] = (df['normalized_translation_len'] + df['normalized_translation_eval_count']) / 2
df['composite_configuration_score'] = (df['normalized_configuration_len'] + df['normalized_configuration_eval_count']) / 2
df['composite_total_score'] = (df['normalized_total_len'] + df['normalized_total_eval_count']) / 2

# Alternative composite score using z-scores
df['composite_zscore'] = (df['normalized_total_len_zscore'] + df['normalized_total_time_zscore']) / 2

# Print statistical summaries to ensure data is reasonable
print("\nStatistical summary of composite scores and total_duration_time:")
print(df[['composite_total_score', 'total_duration_time', 'translation_len', 'configuration_len']].describe())

# Sort the DataFrame based on 'total_duration_time' for better visualization
df = df.sort_values(by='total_duration_time')

# Create a composite efficiency score (lower time + higher complexity = more efficient)
# Normalize efficiency: higher is better
df['efficiency_score'] = (df['composite_total_score'] * 100) / (df['total_duration_time'] + 0.1)

# Define categories based on LLM Config Agent column
# Since we don't have a 'Type' column, we'll create categories based on the model
df['Model_Type'] = df['LLM Config Agent'].fillna('Unknown')

# Create category mapping for different models
model_categories = {}
unique_models = df['Model_Type'].unique()
print(f"\nUnique models found: {unique_models}")

# Assign colors based on model type
model_colors = {
    'Zephyr-RAG': 'blue',
    'Zephyr-RAG (default)': 'blue',
    'Unknown': 'grey'
}

# For any other models, assign random colors
other_models = [m for m in unique_models if m not in model_colors]
color_palette = ['orange', 'red', 'green', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
for i, model in enumerate(other_models):
    model_colors[model] = color_palette[i % len(color_palette)]

print("\nColor mapping for models:")
for model, color in model_colors.items():
    print(f"  {model}: {color}")

# Create a complexity category (based on composite score)
df['complexity_category'] = pd.cut(df['composite_total_score'], 
                                   bins=[0, 0.33, 0.66, 1.0], 
                                   labels=['Low', 'Medium', 'High'])

print("\nComplexity category distribution:")
print(df['complexity_category'].value_counts())

# Create scatter plot 1: Composite Score vs Total Time
plt.figure(figsize=(14, 8))
for model in df['Model_Type'].unique():
    df_model = df[df['Model_Type'] == model]
    plt.scatter(df_model['composite_total_score'], df_model['total_duration_time'], 
               color=model_colors.get(model, 'grey'), alpha=0.6, s=100, label=model)

plt.xlabel('Complexity Score (0: low complexity, 1: high complexity)', fontsize=24)
plt.ylabel('Total Time (Minutes)', fontsize=24)
plt.title('Complexity vs Total Time by Model', fontsize=28, fontweight='bold')
plt.legend(loc='upper left', fontsize=16, bbox_to_anchor=(1, 1))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Create scatter plot 2: Translation Length vs Configuration Time
plt.figure(figsize=(14, 8))
for model in df['Model_Type'].unique():
    df_model = df[df['Model_Type'] == model]
    plt.scatter(df_model['translation_len'], df_model['configuration_time_min'], 
               color=model_colors.get(model, 'grey'), alpha=0.6, s=100, label=model)

plt.xlabel('Translation Steps Length (characters)', fontsize=24)
plt.ylabel('Configuration Time (Minutes)', fontsize=24)
plt.title('Translation Length vs Configuration Time by Model', fontsize=28, fontweight='bold')
plt.legend(loc='upper left', fontsize=16, bbox_to_anchor=(1, 1))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Create a box plot for total duration time by model
plt.figure(figsize=(14, 8))
df.boxplot(column='total_duration_time', by='Model_Type', grid=True, rot=45)
plt.xlabel('Model', fontsize=24)
plt.ylabel('Total Time (Minutes)', fontsize=24)
plt.title('Total Duration Time Distribution by Model', fontsize=28, fontweight='bold')
plt.suptitle('')  # Remove default title
plt.tight_layout()
plt.show()

# Create a heatmap of correlations
plt.figure(figsize=(12, 10))
correlation_matrix = df[['translation_len', 'configuration_len', 'total_len', 
                         'Steps Time', 'Configuration Time', 'total_duration_time',
                         'composite_total_score']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Key Metrics', fontsize=24, fontweight='bold')
plt.tight_layout()
plt.show()

# Create a bar plot of average composite score by model
plt.figure(figsize=(14, 8))
avg_scores = df.groupby('Model_Type')['composite_total_score'].mean().sort_values(ascending=False)
avg_scores.plot(kind='bar', color='skyblue', edgecolor='black')
plt.xlabel('Model', fontsize=24)
plt.ylabel('Average Complexity Score', fontsize=24)
plt.title('Average Complexity Score by Model', fontsize=28, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Create a bar plot of average total time by model
plt.figure(figsize=(14, 8))
avg_time = df.groupby('Model_Type')['total_duration_time'].mean().sort_values()
avg_time.plot(kind='bar', color='lightcoral', edgecolor='black')
plt.xlabel('Model', fontsize=24)
plt.ylabel('Average Total Time (Minutes)', fontsize=24)
plt.title('Average Total Time by Model', fontsize=28, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Create a histogram of composite scores
plt.figure(figsize=(14, 8))
plt.hist(df['composite_total_score'], bins=20, color='green', alpha=0.7, edgecolor='black')
plt.xlabel('Complexity Score', fontsize=24)
plt.ylabel('Frequency', fontsize=24)
plt.title('Distribution of Complexity Scores', fontsize=28, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Print summary statistics by model
print("\n" + "="*80)
print("SUMMARY STATISTICS BY MODEL")
print("="*80)
for model in df['Model_Type'].unique():
    df_model = df[df['Model_Type'] == model]
    print(f"\n{model}:")
    print(f"  Number of requirements: {len(df_model)}")
    print(f"  Average Total Time: {df_model['total_duration_time'].mean():.2f} min")
    print(f"  Average Complexity Score: {df_model['composite_total_score'].mean():.3f}")
    print(f"  Average Translation Length: {df_model['translation_len'].mean():.0f} chars")
    print(f"  Average Configuration Length: {df_model['configuration_len'].mean():.0f} chars")
    print(f"  Average Steps Time: {df_model['Steps Time'].mean():.2f} sec")
    print(f"  Average Configuration Time: {df_model['Configuration Time'].mean():.2f} sec")

# Print overall statistics
print("\n" + "="*80)
print("OVERALL STATISTICS")
print("="*80)
print(f"Total requirements analyzed: {len(df)}")
print(f"Average Total Time: {df['total_duration_time'].mean():.2f} min")
print(f"Average Complexity Score: {df['composite_total_score'].mean():.3f}")
print(f"Correlation between complexity and time: {df['composite_total_score'].corr(df['total_duration_time']):.3f}")