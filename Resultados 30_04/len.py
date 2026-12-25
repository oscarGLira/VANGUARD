import pandas as pd

# Try to read the dataset from the CSV file with proper handling
try:
    # First, try reading with comma delimiter and proper quote handling
    df = pd.read_csv('llmdata.csv', quotechar='"', escapechar='\\')
    print(f"Successfully loaded with comma delimiter")
except Exception as e:
    print(f"Error reading with comma delimiter: {e}")
    try:
        # Try reading with semicolon delimiter if comma doesn't work
        df = pd.read_csv('llmdata.csv', delimiter=';', quotechar='"')
        print(f"Successfully loaded with semicolon delimiter")
    except Exception as e2:
        print(f"Error reading the CSV file: {e2}")
        exit(1)

# Check the actual column names
print("\nActual column names in the dataset:")
print(df.columns.tolist())

# Clean up column names (remove any leading/trailing spaces)
df.columns = df.columns.str.strip()

# Display the first few rows to verify
print("\nFirst few rows of the dataset:")
print(df.head())

# Check if the required columns exist
if 'Requirement Steps' in df.columns and 'LLM Configuration Answer' in df.columns:
    # Calculate the translation_len (length of 'Requirement Steps') 
    # and configuration_len (length of 'LLM Configuration Answer')
    df['translation_len'] = df['Requirement Steps'].astype(str).apply(len)
    df['configuration_len'] = df['LLM Configuration Answer'].astype(str).apply(len)
    
    print("\nLengths calculated successfully!")
    print(f"Translation length range: {df['translation_len'].min()} - {df['translation_len'].max()} characters")
    print(f"Configuration length range: {df['configuration_len'].min()} - {df['configuration_len'].max()} characters")
    
    # Save the updated dataset with new columns into a new CSV file
    df.to_csv('llmdata_with_lengths.csv', index=False)
    
    # Print out the updated dataframe to verify
    print("\nUpdated dataset with calculated lengths (first 5 rows):")
    print(df[['Requirement', 'translation_len', 'configuration_len']].head())
    
    # Print summary statistics
    print("\n" + "="*50)
    print("SUMMARY STATISTICS")
    print("="*50)
    print(f"Total number of requirements: {len(df)}")
    print(f"\nTranslation Steps Length:")
    print(f"  Mean: {df['translation_len'].mean():.2f} characters")
    print(f"  Median: {df['translation_len'].median():.2f} characters")
    print(f"  Std Dev: {df['translation_len'].std():.2f} characters")
    print(f"  Min: {df['translation_len'].min()} characters")
    print(f"  Max: {df['translation_len'].max()} characters")
    print(f"\nConfiguration Answer Length:")
    print(f"  Mean: {df['configuration_len'].mean():.2f} characters")
    print(f"  Median: {df['configuration_len'].median():.2f} characters")
    print(f"  Std Dev: {df['configuration_len'].std():.2f} characters")
    print(f"  Min: {df['configuration_len'].min()} characters")
    print(f"  Max: {df['configuration_len'].max()} characters")
    
else:
    print("\nERROR: Required columns are missing!")
    print(f"Available columns: {df.columns.tolist()}")
    print("\nExpected columns: 'Requirement Steps' and 'LLM Configuration Answer'")
    
    # Try to identify what columns are actually available
    print("\nTrying to find similar column names:")
    for col in df.columns:
        if 'step' in col.lower() or 'requirement' in col.lower():
            print(f"  - '{col}' (might be related to Requirement Steps)")
        if 'config' in col.lower() or 'answer' in col.lower() or 'llm' in col.lower():
            print(f"  - '{col}' (might be related to LLM Configuration Answer)")
    
    exit(1)

# Optional: Create a visualization of the length distributions
try:
    import matplotlib.pyplot as plt
    import numpy as np
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram for translation_len
    ax1.hist(df['translation_len'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Translation Steps Length (characters)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of Translation Steps Length', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add mean and median lines
    ax1.axvline(df['translation_len'].mean(), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {df["translation_len"].mean():.0f}')
    ax1.axvline(df['translation_len'].median(), color='green', linestyle='dashed', linewidth=2, label=f'Median: {df["translation_len"].median():.0f}')
    ax1.legend()
    
    # Histogram for configuration_len
    ax2.hist(df['configuration_len'], bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Configuration Answer Length (characters)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Configuration Answer Length', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add mean and median lines
    ax2.axvline(df['configuration_len'].mean(), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {df["configuration_len"].mean():.0f}')
    ax2.axvline(df['configuration_len'].median(), color='green', linestyle='dashed', linewidth=2, label=f'Median: {df["configuration_len"].median():.0f}')
    ax2.legend()
    
    plt.suptitle('Text Length Analysis for RAG Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('length_distribution.png', dpi=300, bbox_inches='tight')
    print("\nVisualization saved as 'length_distribution.png'")
    plt.show()
    
except ImportError:
    print("\nMatplotlib not available. Skipping visualization.")
except Exception as e:
    print(f"\nError creating visualization: {e}")