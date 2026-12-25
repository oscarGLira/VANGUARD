import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# Define the directory containing CSV files
csv_dir = r"C:\Users\Oscar Gonzalez\Desktop\Unicamp\Research\Finetuning\Models Results 2\Formated"

# RAG file path
rag_file = r"C:\Users\Oscar Gonzalez\Desktop\rag_syntax_format_configuration.xlsx"

# Colors for different evaluation types
colors = {
    "Incorrect": "#FF6F61",  # Coral
    "Partially Correct": "#4292d0",  # Blue
    "Correct": "#00599e"  # Dark Blue
}

# Function to clean and format model names from file names
def format_model_name(filename):
    # Remove file extension
    name = os.path.splitext(filename)[0]
    
    # Replace underscores with spaces
    name = name.replace('_', ' ')
    
    # Special case for original SLM file
    if 'originalslm' in filename.lower():
        return 'Base Model (Zephyr)'
    
    # Special case: if filename contains "zephyr" and "zeroshot"
    if 'zephyr' in filename.lower() and 'zeroshot' in filename.lower():
        return 'Zephyr Zero Shot (Zephyr)'
    
    # Special case: if filename contains "zephyr" and "fewshot"
    if 'zephyr' in filename.lower() and 'fewshot' in filename.lower():
        return 'Zephyr Few Shot (Zephyr)'
    
    # Capitalize first letter of each word
    name = ' '.join(word.capitalize() for word in name.split())
    
    return name

def load_and_process_csv_file(filepath):
    """Load CSV file and process it properly, handling semicolon delimiters."""
    csv_filename = os.path.basename(filepath)
    
    try:
        # First try to read with default comma delimiter
        try:
            data = pd.read_csv(filepath)
            # If only one column and it contains semicolons, it's semicolon-separated
            if len(data.columns) == 1 and ';' in str(data.iloc[0, 0]):
                raise ValueError("Semicolon detected, need to reparse")
        except (ValueError, pd.errors.ParserError):
            # Try reading with semicolon delimiter
            data = pd.read_csv(filepath, delimiter=';')
        
        # Clean up column names (remove extra spaces)
        data.columns = [col.strip() for col in data.columns]
        
        # Check if we need to rename any columns (some files have extra spaces)
        column_mapping = {}
        for col in data.columns:
            col_clean = col.strip()
            if col_clean != col:
                column_mapping[col] = col_clean
        
        if column_mapping:
            data = data.rename(columns=column_mapping)
        
        # Convert evaluation columns to numeric if they exist
        eval_columns = ['Syntax', 'Format', 'Configuration']
        for col in eval_columns:
            if col in data.columns:
                # Try to convert to numeric, coerce errors to NaN, then fill with 0
                data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0).astype(int)
        
        # Find model column (case insensitive)
        model_col = None
        for col in data.columns:
            if 'model' in col.lower():
                model_col = col
                break
        
        if model_col is None:
            print(f"  Warning: Could not find model column in {csv_filename}")
            return None
        
        return data
    
    except Exception as e:
        print(f"  Error loading {csv_filename}: {str(e)}")
        return None

def load_rag_results():
    """Load RAG results from the specific Excel file."""
    rag_data = {}
    
    if not os.path.exists(rag_file):
        print(f"RAG file not found: {rag_file}")
        return rag_data
    
    print(f"\n{'='*60}")
    print(f"Loading RAG results from: {os.path.basename(rag_file)}")
    print('='*60)
    
    try:
        # Load the Excel file
        data = pd.read_excel(rag_file)
        print(f"  Loaded {len(data)} rows")
        print(f"  Columns found: {list(data.columns)}")
        
        # Clean column names
        data.columns = [str(col).strip() for col in data.columns]
        
        # Process each evaluation type
        for eval_type in ['Syntax', 'Format', 'Configuration']:
            if eval_type not in data.columns:
                print(f"  {eval_type} column not found in RAG file")
                continue
            
            # Calculate percentages
            total = len(data)
            scores = data[eval_type].value_counts()
            
            # Assuming scoring: 1=Correct, 0=Partially Correct, -1=Incorrect
            correct = scores.get(1, 0)
            partial = scores.get(0, 0)
            incorrect = scores.get(-1, 0)
            
            # If no -1 or 0 found, try alternative scoring (2=correct, 1=partial, 0=incorrect)
            if incorrect == 0 and partial == 0 and correct == 0:
                correct = scores.get(2, 0)
                partial = scores.get(1, 0)
                incorrect = scores.get(0, 0)
            
            # Store RAG results with specific name
            model_name = "Zephyr (SLM_netconfig + RAG)"
            
            rag_data[eval_type] = {
                model_name: {
                    'Incorrect': float((incorrect / total * 100) if total > 0 else 0),
                    'Partially Correct': float((partial / total * 100) if total > 0 else 0),
                    'Correct': float((correct / total * 100) if total > 0 else 0),
                    'counts': {
                        'correct': correct,
                        'partial': partial,
                        'incorrect': incorrect,
                        'total': total
                    },
                    'File': os.path.basename(rag_file),
                    'Internal_Model': 'Zephyr-RAG',
                    'Evaluation_Type': eval_type,
                    'Total_Count': total
                }
            }
            
            print(f"  {eval_type}: Correct={correct}({correct/total*100:.1f}%) "
                  f"Partial={partial}({partial/total*100:.1f}%) "
                  f"Incorrect={incorrect}({incorrect/total*100:.1f}%)")
    
    except Exception as e:
        print(f"  Error loading RAG file: {str(e)}")
    
    return rag_data

def extract_model_short_name(full_model_name):
    """Extract a short, readable name from the full model name."""
    if not isinstance(full_model_name, str):
        return str(full_model_name)
    
    # Remove common prefixes and suffixes
    model_lower = full_model_name.lower()
    
    # Check for specific model names
    if 'base' in model_lower:
        return 'Base'
    elif 'model 1' in model_lower:
        return 'Model 1'
    elif 'model 2' in model_lower:
        return 'Model 2'
    elif 'model 3' in model_lower or 'slm_netconfig' in model_lower:
        return 'Model 3'
    elif 'gpt-4o-mini' in model_lower:
        return 'GPT-4o-mini'
    elif 'llama3.1:8b' in model_lower:
        return 'Llama3.1-8B'
    elif 'llama3:8b' in model_lower:
        return 'Llama3-8B'
    elif 'zephyr-config-agent' in model_lower:
        return 'Zephyr-CA'
    elif 'zephyr:latest' in model_lower:
        return 'Zephyr'
    elif 'rag' in model_lower:
        return 'SLM_netconfig + RAG'
    else:
        # Try to extract last part after slash or colon
        parts = full_model_name.split('/')
        if len(parts) > 1:
            name = parts[-1]
        else:
            name = full_model_name
        
        # Remove version tags
        name = name.split(':')[0]
        
        return name.strip()

def plot_all_csv_files_single_graph():
    """Plot ALL CSV files in a single graph for each evaluation type, including RAG results."""
    # Get ALL CSV files in the directory
    all_files = glob.glob(os.path.join(csv_dir, "*.csv"))
    
    # Filter out summary files and diagnostic reports
    csv_files = [f for f in all_files 
                 if not any(x in os.path.basename(f).lower() 
                          for x in ['summary', 'diagnostic', 'fixed_', 'all_models'])]
    
    if not csv_files:
        print(f"No CSV files found in directory: {csv_dir}")
        return
    
    print(f"Found {len(csv_files)} CSV file(s):")
    for csv_file in csv_files:
        print(f"  - {os.path.basename(csv_file)}")
    
    # Load RAG results
    rag_results = load_rag_results()
    
    # Evaluation types to process
    evaluation_types = ['Syntax', 'Format', 'Configuration']
    
    # Create a separate graph for each evaluation type
    for eval_type in evaluation_types:
        print(f"\n{'='*60}")
        print(f"Processing {eval_type} evaluation...")
        print('='*60)
        
        fig, ax = plt.subplots(figsize=(20, 10))
        
        all_model_data = {}  # Store data for all models from all files
        x_labels = []  # Labels for x-axis
        
        # Process ALL CSV files (regular models)
        for csv_file in csv_files:
            csv_filename = os.path.basename(csv_file)
            base_model_name = format_model_name(csv_filename)
            
            print(f"  Processing: {csv_filename}")
            
            # Load and process the CSV file
            data = load_and_process_csv_file(csv_file)
            if data is None:
                print(f"    Skipping due to loading error")
                continue
            
            # Check if this evaluation type exists in the file
            if eval_type not in data.columns:
                print(f"    Warning: No '{eval_type}' column found")
                continue
            
            # Find model column
            model_column = None
            for col in data.columns:
                if 'model' in col.lower():
                    model_column = col
                    break
            
            if not model_column:
                print(f"    Warning: Could not identify model column")
                continue
            
            # Get unique models in this CSV file
            models_in_file = data[model_column].unique()
            
            print(f"    Found {len(models_in_file)} model(s): {', '.join(str(m) for m in models_in_file[:3])}{'...' if len(models_in_file) > 3 else ''}")
            
            # Process each model in the CSV file
            for model in models_in_file:
                # Skip nan values
                if pd.isna(model) or str(model).lower() == 'nan':
                    continue
                    
                model_data = data[data[model_column] == model]
                total_count = len(model_data)
                
                if total_count == 0:
                    continue
                
                # Clean model name
                model_clean = str(model).strip()
                model_clean_lower = model_clean.lower()
                
                # SPECIAL FILTERING FOR ZEPHYR.CSV: ONLY KEEP MODEL 3 (SLM_netconfig)
                # Skip Model 1 and Model 2 from zephyr.csv
                if csv_filename == 'zephyr.csv':
                    if 'model 1' in model_clean_lower or model_clean_lower == 'model1' or 'base' in model_clean_lower:
                        print(f"      SKIPPING Model 1 (Base) from zephyr.csv")
                        continue
                    elif 'model 2' in model_clean_lower or model_clean_lower == 'model2' or 'requirements finetuned' in model_clean_lower:
                        print(f"      SKIPPING Model 2 (Requirements Finetuned) from zephyr.csv")
                        continue
                    elif 'model 3' in model_clean_lower or model_clean_lower == 'model3' or 'slm_netconfig' in model_clean_lower:
                        print(f"      KEEPING Model 3 (SLM_netconfig) from zephyr.csv")
                        # Rename to Zephyr (SLM_netconfig) for consistency
                        model_clean = 'Zephyr (SLM_netconfig)'
                    else:
                        # If no match, check if it's actually Model 3
                        if model_clean not in ['Base', 'Requirements Finetuned']:
                            print(f"      KEEPING: {model_clean}")
                        else:
                            print(f"      SKIPPING: {model_clean}")
                            continue
                
                # Calculate percentages
                try:
                    # Count occurrences of each score
                    scores = model_data[eval_type].value_counts()
                    
                    incorrect_count = scores.get(-1, 0)
                    partial_count = scores.get(0, 0)
                    correct_count = scores.get(1, 0)
                    
                    # Calculate percentages
                    incorrect_pct = (incorrect_count / total_count) * 100
                    partial_pct = (partial_count / total_count) * 100
                    correct_pct = (correct_count / total_count) * 100
                    
                    # Create label based on filename
                    label = base_model_name
                    
                    # For files with multiple models, add model name
                    if len(models_in_file) > 1:
                        model_short = extract_model_short_name(model_clean)
                        
                        # Special handling for zephyr.csv (already filtered to only Model 3)
                        if csv_filename == 'zephyr.csv':
                            label = 'Zephyr (SLM_netconfig)'
                        else:
                            label = f"{base_model_name} ({model_short})"
                    else:
                        label = base_model_name
                    
                    # Ensure label is unique
                    if label in all_model_data:
                        # Add a number to make it unique
                        counter = 1
                        while f"{label}_{counter}" in all_model_data:
                            counter += 1
                        label = f"{label}_{counter}"
                    
                    all_model_data[label] = {
                        'Incorrect': float(incorrect_pct),
                        'Partially Correct': float(partial_pct),
                        'Correct': float(correct_pct),
                        'File': csv_filename,
                        'Internal_Model': model_clean,
                        'Total_Count': total_count,
                        'Evaluation_Type': eval_type,
                        'counts': {
                            'correct': correct_count,
                            'partial': partial_count,
                            'incorrect': incorrect_count,
                            'total': total_count
                        }
                    }
                    
                    # Only add label if not already added
                    if label not in x_labels:
                        x_labels.append(label)
                    
                    print(f"      Model: {model_clean[:40]}{'...' if len(model_clean) > 40 else ''}")
                    print(f"        Display as: {label}")
                    print(f"        Incorrect: {incorrect_pct:.1f}%, Partial: {partial_pct:.1f}%, Correct: {correct_pct:.1f}%")
                    
                except Exception as e:
                    print(f"      Error processing model {model}: {str(e)}")
                    continue
        
        # Add RAG results if available for this evaluation type
        if rag_results and eval_type in rag_results:
            print(f"\n  Adding RAG results for {eval_type}...")
            for rag_model_name, rag_model_data in rag_results[eval_type].items():
                # Check if model already exists
                final_label = rag_model_name
                if final_label in all_model_data:
                    counter = 1
                    while f"{final_label}_{counter}" in all_model_data:
                        counter += 1
                    final_label = f"{final_label}_{counter}"
                
                all_model_data[final_label] = rag_model_data
                
                if final_label not in x_labels:
                    x_labels.append(final_label)
                
                print(f"    Added RAG model: {final_label}")
                print(f"      Correct: {rag_model_data['Correct']:.1f}%, "
                      f"Partial: {rag_model_data['Partially Correct']:.1f}%, "
                      f"Incorrect: {rag_model_data['Incorrect']:.1f}%")
        
        if not all_model_data:
            print(f"  No valid data found for {eval_type} evaluation.")
            plt.close(fig)
            continue
        
        print(f"\n  Total models to plot for {eval_type}: {len(all_model_data)}")
        
        # Sort labels for consistent ordering
        def sort_key(label):
            # Priority ordering - put RAG model at the end
            if 'RAG' in label:
                return (100, label)
            elif 'Zephyr (SLM_netconfig)' in label:
                return (1, label)
            elif 'Zephyr Zero Shot' in label:
                return (2, label)
            elif 'Zephyr Few Shot' in label:
                return (3, label)
            elif 'Gpt4o Zero Shot' in label:
                return (4, label)
            elif 'Gpt4o Few Shot' in label:
                return (5, label)
            elif 'Llama Zero Shot' in label:
                return (6, label)
            elif 'Llama Few Shot' in label:
                return (7, label)
            else:
                return (50, label)
        
        x_labels.sort(key=sort_key)
        
        # Prepare data for plotting
        x = np.arange(len(x_labels))
        
        # Extract data in correct order
        incorrect_values = [all_model_data[label]['Incorrect'] for label in x_labels]
        partially_correct_values = [all_model_data[label]['Partially Correct'] for label in x_labels]
        correct_values = [all_model_data[label]['Correct'] for label in x_labels]
        
        # Plot stacked bars
        bar_width = 0.6
        
        # Plot Incorrect (bottom layer)
        ax.bar(x, incorrect_values, width=bar_width, 
               label="Incorrect", color=colors["Incorrect"], edgecolor='black', linewidth=0.5)
        
        # Plot Partially Correct (middle layer) - stacked on top of Incorrect
        ax.bar(x, partially_correct_values, width=bar_width, 
               label="Partially Correct", color=colors["Partially Correct"], 
               bottom=incorrect_values, edgecolor='black', linewidth=0.5)
        
        # Plot Correct (top layer) - stacked on top of both
        ax.bar(x, correct_values, width=bar_width, 
               label="Correct", color=colors["Correct"], 
               bottom=[i + p for i, p in zip(incorrect_values, partially_correct_values)], 
               edgecolor='black', linewidth=0.5)
        
        # Formatting
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=10, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_title(f'{eval_type} Evaluation - All Models (including RAG)', fontsize=16, fontweight='bold', pad=20)
        
        # Add legend
        ax.legend(title='Evaluation', fontsize=10, title_fontsize=11, 
                 loc='upper right', framealpha=0.9)
        
        # Add grid
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        
        # Set y-axis limit to 100%
        ax.set_ylim(0, 100)
        
        # Add percentage labels on bars
        for i in range(len(x_labels)):
            total_height = 0
            # Add label for incorrect segment if > 5%
            if incorrect_values[i] > 5:
                ax.text(i, incorrect_values[i]/2, f'{incorrect_values[i]:.0f}%', 
                       ha='center', va='center', fontsize=8, fontweight='bold', color='white')
            total_height += incorrect_values[i]
            
            # Add label for partial segment if > 5%
            if partially_correct_values[i] > 5:
                ax.text(i, total_height + partially_correct_values[i]/2, f'{partially_correct_values[i]:.0f}%', 
                       ha='center', va='center', fontsize=8, fontweight='bold', color='black')
            total_height += partially_correct_values[i]
            
            # Add label for correct segment if > 5%
            if correct_values[i] > 5:
                ax.text(i, total_height + correct_values[i]/2, f'{correct_values[i]:.0f}%', 
                       ha='center', va='center', fontsize=8, fontweight='bold', color='white')
        
        plt.tight_layout()
        
        # Save the plot
        output_filename = f"ALL_MODELS_{eval_type}_EVALUATION_WITH_RAG.png"
        output_path = os.path.join(csv_dir, output_filename)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        print(f"\n  Saved {eval_type} evaluation plot to: {output_path}")
        
        # Print summary table
        print(f"\n  {eval_type} Evaluation Summary:")
        print("  " + "-" * 120)
        print(f"  {'Model':<45} {'Incorrect':<10} {'Partial':<10} {'Correct':<10} {'Samples':<10}")
        print("  " + "-" * 120)
        for label in x_labels:
            data = all_model_data[label]
            print(f"  {label:<45} {data['Incorrect']:>6.1f}%     {data['Partially Correct']:>6.1f}%     {data['Correct']:>6.1f}%     {data['Total_Count']:>6}")
        
        # Create individual CSV file with the data
        summary_data = []
        for label in x_labels:
            data = all_model_data[label]
            summary_data.append({
                'Model_Display_Name': label,
                'Model_Internal_Name': data.get('Internal_Model', 'RAG'),
                'Incorrect (%)': round(data['Incorrect'], 2),
                'Partially Correct (%)': round(data['Partially Correct'], 2),
                'Correct (%)': round(data['Correct'], 2),
                'Total_Samples': data['Total_Count'],
                'Source_File': data.get('File', 'RAG_Results')
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_csv_path = os.path.join(csv_dir, f"summary_{eval_type}_evaluation_with_rag.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"  Saved summary data to: {summary_csv_path}")
        
        # Show the plot
        plt.show()

# Run the main function
if __name__ == "__main__":
    print("=" * 70)
    print("PROCESSING ALL CSV FILES - SINGLE GRAPH PER EVALUATION TYPE")
    print("WITH RAG RESULTS FROM EXCEL FILE")
    print("=" * 70)
    
    # Process all files and create graphs directly
    plot_all_csv_files_single_graph()
    
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE!")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("FILES GENERATED:")
    print("1. PNG graphs for Syntax, Format, and Configuration evaluations (with RAG)")
    print("2. CSV summary files for each evaluation type (with RAG)")
    print("3. RAG model appears as 'Zephyr (SLM_netconfig + RAG)'")
    print("4. Only Model 3 (SLM_netconfig) from zephyr.csv is included")
    print("=" * 70)