import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the datasets
print("="*80)
print("LOADING DATASETS")
print("="*80)

# Load the RAG results data
df_rag = pd.read_csv('llmdata_final.csv')
print(f"\nLoaded llmdata_final.csv: {df_rag.shape[0]} rows, {df_rag.shape[1]} columns")

# Load the reference graph data to understand the structure
df_graph = pd.read_csv(r'C:\Users\Oscar Gonzalez\Desktop\Unicamp\Research\RAG\results\graph_data_final.csv')
print(f"Loaded graph_data_final.csv: {df_graph.shape[0]} rows, {df_graph.shape[1]} columns")

print("\nColumns in graph_data_final.csv:")
print(df_graph.columns.tolist())

print("\nFirst few rows of graph_data_final.csv:")
print(df_graph.head())

# Create a new dataframe with similar structure to graph_data_final.csv
df_matched = pd.DataFrame()

# Calculate composite_total_score (similar to graph_data_final)
# Using the formula from the original code but adapted to our data
print("\n" + "="*80)
print("CALCULATING METRICS")
print("="*80)

# Convert time columns to minutes for consistency
df_rag['Type_time_min'] = df_rag['Type time'] / 60
df_rag['Steps_time_min'] = df_rag['Steps Time'] / 60
df_rag['Configuration_time_min'] = df_rag['Configuration Time'] / 60
df_rag['Total_time_min'] = df_rag['Total Time'] / 60

# Calculate normalized metrics
# Normalize translation length
df_rag['norm_translation_len'] = (df_rag['translation_len'] - df_rag['translation_len'].min()) / (df_rag['translation_len'].max() - df_rag['translation_len'].min())

# Normalize configuration length
df_rag['norm_configuration_len'] = (df_rag['configuration_len'] - df_rag['configuration_len'].min()) / (df_rag['configuration_len'].max() - df_rag['configuration_len'].min())

# Normalize Type time (classification time)
df_rag['norm_type_time'] = (df_rag['Type_time_min'] - df_rag['Type_time_min'].min()) / (df_rag['Type_time_min'].max() - df_rag['Type_time_min'].min())

# Normalize Steps time
df_rag['norm_steps_time'] = (df_rag['Steps_time_min'] - df_rag['Steps_time_min'].min()) / (df_rag['Steps_time_min'].max() - df_rag['Steps_time_min'].min())

# Normalize Configuration time
df_rag['norm_config_time'] = (df_rag['Configuration_time_min'] - df_rag['Configuration_time_min'].min()) / (df_rag['Configuration_time_min'].max() - df_rag['Configuration_time_min'].min())

# Normalize Total time
df_rag['norm_total_time'] = (df_rag['Total_time_min'] - df_rag['Total_time_min'].min()) / (df_rag['Total_time_min'].max() - df_rag['Total_time_min'].min())

# Calculate composite scores (similar to the original graph data)
# Using a weighted combination of different metrics
df_rag['composite_total_score'] = (
    df_rag['norm_translation_len'] * 0.25 +
    df_rag['norm_configuration_len'] * 0.25 +
    df_rag['norm_type_time'] * 0.20 +
    df_rag['norm_steps_time'] * 0.15 +
    df_rag['norm_config_time'] * 0.15
)

# Normalize composite score to [0, 1] range
df_rag['composite_total_score'] = (df_rag['composite_total_score'] - df_rag['composite_total_score'].min()) / (df_rag['composite_total_score'].max() - df_rag['composite_total_score'].min())

# Alternative composite score calculation (matching the pattern in graph_data_final)
df_rag['complexity_score'] = (
    (df_rag['translation_len'] / df_rag['translation_len'].max()) * 0.3 +
    (df_rag['configuration_len'] / df_rag['configuration_len'].max()) * 0.3 +
    (1 - df_rag['Total_time_min'] / df_rag['Total_time_min'].max()) * 0.4
)

# Total duration time in minutes (matching graph_data_final)
df_rag['total_duration_time'] = df_rag['Total_time_min']

# Create Type column (classification categories based on requirement patterns)
# This is a simplified categorization based on keywords in the requirement
def categorize_requirement(requirement):
    req_lower = str(requirement).lower()
    if 'permit' in req_lower or 'allow' in req_lower:
        return 2  # RP (Permit/Allow actions)
    elif 'deny' in req_lower:
        return 3  # ACL (Deny actions)
    elif 'configure' in req_lower or 'set' in req_lower or 'enable' in req_lower:
        return 1  # CP (Configuration)
    elif 'tunnel' in req_lower or 'vpn' in req_lower or 'ipsec' in req_lower:
        return 4  # TN (Tunnels)
    else:
        return 1  # Default to CP

df_rag['Type'] = df_rag['Requirement'].apply(categorize_requirement)

# Create Category column based on Type
category_map = {1: 'CP', 2: 'RP', 3: 'ACL', 4: 'TN'}
df_rag['Category'] = df_rag['Type'].map(category_map)

# Create the matched dataframe with same columns as graph_data_final
df_matched['composite_total_score'] = df_rag['composite_total_score']
df_matched['total_duration_time'] = df_rag['total_duration_time']
df_matched['Type'] = df_rag['Type']
df_matched['Category'] = df_rag['Category']

# Add additional useful columns
df_matched['Requirement'] = df_rag['Requirement']
df_matched['translation_len'] = df_rag['translation_len']
df_matched['configuration_len'] = df_rag['configuration_len']
df_matched['total_time_min'] = df_rag['Total_time_min']
df_matched['complexity_score'] = df_rag['complexity_score']
df_matched['LLM_Config_Agent'] = df_rag['LLM Config Agent']

# Sort by total_duration_time for consistent plotting
df_matched = df_matched.sort_values('total_duration_time')

# Print summary statistics
print("\n" + "="*80)
print("MATCHED DATASET SUMMARY")
print("="*80)
print(f"\nTotal requirements: {len(df_matched)}")
print(f"Composite Score range: {df_matched['composite_total_score'].min():.4f} - {df_matched['composite_total_score'].max():.4f}")
print(f"Total Time range: {df_matched['total_duration_time'].min():.2f} - {df_matched['total_duration_time'].max():.2f} minutes")

print("\nCategory distribution:")
print(df_matched['Category'].value_counts())

print("\nStatistical summary:")
print(df_matched[['composite_total_score', 'total_duration_time']].describe())

# Save the matched dataset for later use
df_matched.to_csv('llmdata_matched.csv', index=False)
print("\nSaved matched dataset to 'llmdata_matched.csv'")

# Create visualizations similar to graph_data_final
print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# Set up the plotting style
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (12, 8)

# Define colors for categories
category_colors = {
    'CP': 'blue',
    'RP': 'orange',
    'ACL': 'red',
    'TN': 'green'
}

# Graph 1: Scatter plot of Composite Score vs Total Time (similar to graph_data_final)
fig, ax = plt.subplots(figsize=(14, 8))

for category in df_matched['Category'].unique():
    subset = df_matched[df_matched['Category'] == category]
    ax.scatter(subset['composite_total_score'], subset['total_duration_time'], 
               label=category, alpha=0.6, s=80, 
               color=category_colors.get(category, 'gray'))

ax.set_xlabel('Complexity Score (0: low, 1: high)', fontsize=14)
ax.set_ylabel('Total Time (Minutes)', fontsize=14)
ax.set_title('Complexity vs Total Time by Category (RAG Results)', fontsize=16, fontweight='bold')
ax.legend(loc='upper left', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rag_complexity_vs_time.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 2: Box plot of Total Time by Category
fig, ax = plt.subplots(figsize=(12, 8))
df_matched.boxplot(column='total_duration_time', by='Category', ax=ax, grid=True)
ax.set_xlabel('Category', fontsize=14)
ax.set_ylabel('Total Time (Minutes)', fontsize=14)
ax.set_title('Total Time Distribution by Category', fontsize=16, fontweight='bold')
ax.suptitle('')  # Remove default title
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('rag_time_by_category.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 3: Box plot of Composite Score by Category
fig, ax = plt.subplots(figsize=(12, 8))
df_matched.boxplot(column='composite_total_score', by='Category', ax=ax, grid=True)
ax.set_xlabel('Category', fontsize=14)
ax.set_ylabel('Composite Score', fontsize=14)
ax.set_title('Composite Score Distribution by Category', fontsize=16, fontweight='bold')
ax.suptitle('')  # Remove default title
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('rag_score_by_category.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 4: Histogram of Composite Scores
fig, ax = plt.subplots(figsize=(12, 8))
ax.hist(df_matched['composite_total_score'], bins=30, alpha=0.7, edgecolor='black', color='steelblue')
ax.set_xlabel('Composite Score', fontsize=14)
ax.set_ylabel('Frequency', fontsize=14)
ax.set_title('Distribution of Composite Scores', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rag_composite_score_histogram.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 5: Histogram of Total Time
fig, ax = plt.subplots(figsize=(12, 8))
ax.hist(df_matched['total_duration_time'], bins=30, alpha=0.7, edgecolor='black', color='coral')
ax.set_xlabel('Total Time (Minutes)', fontsize=14)
ax.set_ylabel('Frequency', fontsize=14)
ax.set_title('Distribution of Total Time', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rag_time_histogram.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 6: Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
correlation_cols = ['composite_total_score', 'total_duration_time', 'translation_len', 'configuration_len']
correlation_matrix = df_matched[correlation_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f', square=True)
ax.set_title('Correlation Matrix of Key Metrics', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('rag_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 7: Scatter plot with regression line
fig, ax = plt.subplots(figsize=(12, 8))
sns.regplot(data=df_matched, x='composite_total_score', y='total_duration_time', 
            scatter_kws={'alpha':0.5, 's':60}, line_kws={'color':'red', 'linewidth':2})
ax.set_xlabel('Composite Score', fontsize=14)
ax.set_ylabel('Total Time (Minutes)', fontsize=14)
ax.set_title('Composite Score vs Total Time with Regression Line', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rag_regression_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 8: Violin plot of Composite Score by Category
fig, ax = plt.subplots(figsize=(12, 8))
sns.violinplot(data=df_matched, x='Category', y='composite_total_score', palette=category_colors, ax=ax)
ax.set_xlabel('Category', fontsize=14)
ax.set_ylabel('Composite Score', fontsize=14)
ax.set_title('Composite Score Distribution by Category (Violin Plot)', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rag_violin_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Print sample of matched data for verification
print("\n" + "="*80)
print("SAMPLE OF MATCHED DATA")
print("="*80)
print("\nFirst 10 rows of matched dataset:")
print(df_matched[['Requirement', 'Category', 'composite_total_score', 'total_duration_time']].head(10))

# Print comparison with original graph data format
print("\n" + "="*80)
print("COMPARISON WITH ORIGINAL GRAPH DATA FORMAT")
print("="*80)
print(f"\nOriginal graph_data_final.csv columns: {df_graph.columns.tolist()}")
print(f"Matched dataset columns: {df_matched.columns.tolist()}")

print("\nOriginal graph_data_final.csv sample:")
print(df_graph.head(5))

print("\nMatched dataset sample (first 5 rows):")
print(df_matched[['composite_total_score', 'total_duration_time', 'Type', 'Category']].head(5))

print("\n" + "="*80)
print("PROCESSING COMPLETE!")
print("="*80)
print("\nGenerated files:")
print("1. llmdata_matched.csv - Matched dataset with similar structure to graph_data_final.csv")
print("2. rag_complexity_vs_time.png - Scatter plot of complexity vs time")
print("3. rag_time_by_category.png - Box plot of total time by category")
print("4. rag_score_by_category.png - Box plot of composite score by category")
print("5. rag_composite_score_histogram.png - Histogram of composite scores")
print("6. rag_time_histogram.png - Histogram of total time")
print("7. rag_correlation_matrix.png - Correlation heatmap")
print("8. rag_regression_plot.png - Scatter plot with regression line")
print("9. rag_violin_plot.png - Violin plot of scores by category")