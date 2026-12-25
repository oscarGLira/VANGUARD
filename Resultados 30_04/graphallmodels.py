import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

csv_dir = r"C:\Users\Oscar Gonzalez\Desktop\Unicamp\Research\Finetuning\results_all_models_final\formatted"

colors = {
    "Incorrect": "#FF6F61",
    "Partially Correct": "#4292d0",
    "Correct": "#00599e"
}

def format_model_name(filename):
    """Format the base filename for display."""
    name = os.path.splitext(filename)[0]
    name = name.replace('_', ' ')
    if 'originalslm' in filename.lower():
        return 'Base Model (Zephyr)'
    if 'zephyr' in filename.lower() and 'zeroshot' in filename.lower():
        return 'Zephyr Zero Shot (Zephyr)'
    if 'zephyr' in filename.lower() and 'fewshot' in filename.lower():
        return 'Zephyr Few Shot (Zephyr)'
    name = ' '.join(word.capitalize() for word in name.split())
    return name

def load_and_process_excel_file(filepath):
    """Load and process Excel file."""
    try:
        print(f"Loading: {os.path.basename(filepath)}")
        
        # Try different Excel engines
        try:
            data = pd.read_excel(filepath)
        except Exception as e:
            print(f"  Trying openpyxl engine...")
            data = pd.read_excel(filepath, engine='openpyxl')
        
        # Clean column names
        data.columns = [str(col).strip() for col in data.columns]
        
        print(f"  Columns found: {list(data.columns)}")
        print(f"  Shape: {data.shape}")
        
        # Convert evaluation columns to numeric
        for col in ['Syntax', 'Format', 'Configuration']:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0).astype(int)
                print(f"  {col} column converted to numeric")
        
        return data
    except Exception as e:
        print(f"  ERROR loading {filepath}: {e}")
        return None

def extract_model_short_name(full_model_name):
    """Extract short name from model string."""
    if not isinstance(full_model_name, str):
        return str(full_model_name)
    
    model_lower = full_model_name.lower()
    
    # Check for known patterns
    if 'base' in model_lower:
        return 'Base'
    elif 'model 1' in model_lower:
        return 'Model 1'
    elif 'model 2' in model_lower:
        return 'Model 2'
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
    elif 'zephyr' in model_lower:
        return 'Zephyr'
    else:
        # Try to extract clean name
        name = str(full_model_name)
        # Remove common prefixes/suffixes
        name = name.replace('model_', '').replace('model:', '').replace('model-', '')
        # Take last part if separated by /
        if '/' in name:
            name = name.split('/')[-1]
        # Take first part if separated by :
        if ':' in name:
            name = name.split(':')[0]
        
        # Clean up
        name = name.replace('_', ' ').replace('-', ' ').strip()
        # Capitalize first letter of each word
        name = ' '.join(word.capitalize() for word in name.split())
        
        return name if name else str(full_model_name)

def get_model_column(data):
    """Find the model column in the dataframe."""
    # Check for columns containing 'model'
    model_cols = [col for col in data.columns if 'model' in str(col).lower()]
    
    if model_cols:
        return model_cols[0]
    
    # If no model column found, check other possibilities
    possible_cols = ['Model Name', 'Model', 'model_name', 'LLM', 'llm']
    for col in possible_cols:
        if col in data.columns:
            return col
    
    # If still not found, return the first column
    return data.columns[0]

def plot_all_excel_files_single_graph():
    """Plot all models from all Excel files in a single graph."""
    # Look for Excel files
    all_files = glob.glob(os.path.join(csv_dir, "*.xlsx")) + glob.glob(os.path.join(csv_dir, "*.xls"))
    print(f"\n{'='*80}")
    print(f"Searching in directory: {csv_dir}")
    print(f"Total Excel files found: {len(all_files)}")
    
    if all_files:
        print("Files found:")
        for f in all_files:
            print(f"  - {os.path.basename(f)}")
    
    # Filter out summary/diagnostic files
    excel_files = [f for f in all_files if not any(x in os.path.basename(f).lower() 
                    for x in ['summary', 'diagnostic', 'fixed_', 'all_models'])]
    
    print(f"\nFiles after filtering: {len(excel_files)}")
    
    if not excel_files:
        print("ERROR: No Excel files found after filtering!")
        return
    
    evaluation_types = ['Syntax', 'Format', 'Configuration']

    for eval_type in evaluation_types:
        print(f"\n{'='*80}")
        print(f"Processing evaluation type: {eval_type}")
        print('='*80)
        
        fig, ax = plt.subplots(figsize=(22, 10))
        all_model_data = {}
        x_labels = []

        for excel_file in excel_files:
            filename = os.path.basename(excel_file)
            base_model_name = format_model_name(filename)
            print(f"\nProcessing: {filename}")
            
            data = load_and_process_excel_file(excel_file)
            if data is None or data.empty:
                print(f"  Skipping - No data loaded")
                continue
                
            if eval_type not in data.columns:
                print(f"  Skipping - '{eval_type}' column not found")
                continue
            
            # Find model column
            model_column = get_model_column(data)
            print(f"  Using model column: '{model_column}'")
            
            # Get unique models in this file
            models_in_file = data[model_column].unique()
            print(f"  Found {len(models_in_file)} model(s): {models_in_file}")
            
            for model in models_in_file:
                model_data = data[data[model_column] == model]
                total_count = len(model_data)
                
                if total_count == 0:
                    continue
                
                # Count scores (-1, 0, 1)
                scores = model_data[eval_type].value_counts()
                incorrect = scores.get(-1, 0)
                partial = scores.get(0, 0)
                correct = scores.get(1, 0)
                
                # Use model name from the data if available
                if len(models_in_file) > 1:
                    # Multiple models in one file - use the actual model name
                    short_name = extract_model_short_name(str(model))
                    
                    # SIMPLE FIX: Check if it's a GPT or Llama model - use raw name
                    model_str = str(model).lower()
                    if any(keyword in model_str for keyword in ['gpt', 'llama']):
                        label = short_name  # Use raw model name
                    else:
                        label = f"{base_model_name} ({short_name})"
                else:
                    # Single model file
                    short_name = extract_model_short_name(str(model))
                    model_str = str(model).lower()
                    
                    # SIMPLE FIX: Check if it's a GPT or Llama model
                    if any(keyword in model_str for keyword in ['gpt', 'llama']):
                        # For GPT and Llama models, use the extracted short name directly
                        label = short_name
                    else:
                        # For other models, check if filename contains model name
                        if short_name.lower() in filename.lower() or short_name == filename:
                            label = base_model_name
                        else:
                            label = f"{base_model_name} ({short_name})"
                
                # Handle duplicate labels
                original_label = label
                i = 1
                while label in all_model_data:
                    label = f"{original_label}_{i}"
                    i += 1
                
                # Store data
                all_model_data[label] = {
                    'Incorrect': incorrect / total_count * 100,
                    'Partially Correct': partial / total_count * 100,
                    'Correct': correct / total_count * 100,
                    'counts': {'incorrect': incorrect, 'partial': partial, 'correct': correct, 'total': total_count}
                }
                x_labels.append(label)
                
                print(f"    Model: {str(model)[:50]}... -> Label: {label}")
                print(f"      Scores: Incorrect={incorrect}, Partial={partial}, Correct={correct}, Total={total_count}")
                print(f"      Percentages: Incorrect={incorrect/total_count*100:.1f}%, "
                      f"Partial={partial/total_count*100:.1f}%, Correct={correct/total_count*100:.1f}%")
        
        if not all_model_data:
            print(f"\nNo data found for {eval_type} evaluation. Skipping...")
            plt.close(fig)
            continue
        
        # Create plot
        x_labels = list(dict.fromkeys(x_labels))  # Remove duplicates while preserving order
        x = np.arange(len(x_labels))
        
        # Prepare data for stacking
        incorrect_vals = [all_model_data[l]['Incorrect'] for l in x_labels]
        partial_vals = [all_model_data[l]['Partially Correct'] for l in x_labels]
        correct_vals = [all_model_data[l]['Correct'] for l in x_labels]
        
        # Create stacked bars
        ax.bar(x, incorrect_vals, width=0.7, label="Incorrect", color=colors["Incorrect"], 
               edgecolor='black', linewidth=0.5)
        ax.bar(x, partial_vals, width=0.7, bottom=incorrect_vals,
               label="Partially Correct", color=colors["Partially Correct"], 
               edgecolor='black', linewidth=0.5)
        ax.bar(x, correct_vals, width=0.7,
               bottom=[i+p for i,p in zip(incorrect_vals, partial_vals)],
               label="Correct", color=colors["Correct"], 
               edgecolor='black', linewidth=0.5)
        
        # Customize plot
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=12, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model', fontsize=14, fontweight='bold')
        ax.set_title(f'{eval_type} Evaluation - All Models', fontsize=16, fontweight='bold', pad=20)
        ax.legend(title='Evaluation', fontsize=12, title_fontsize=13, loc='upper right')
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 10))
        
        # Add percentage labels on bars
        for i in range(len(x_labels)):
            total = 0
            for val, color_key in zip([incorrect_vals[i], partial_vals[i], correct_vals[i]], 
                                     ["Incorrect", "Partially Correct", "Correct"]):
                if val > 5:  # Only show labels for segments > 5%
                    ax.text(i, total + val/2, f'{val:.1f}%',
                            ha='center', va='center',
                            fontsize=10, fontweight='bold', 
                            color='white' if color_key == "Correct" else 'black')
                total += val
        
        # Adjust layout and save
        plt.tight_layout()
        output_path = os.path.join(csv_dir, f"ALL_MODELS_{eval_type}_EVALUATION.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nSaved plot to: {output_path}")
        plt.show()
        plt.close(fig)
        
        # Print summary
        print(f"\nSummary for {eval_type} evaluation:")
        print("-" * 80)
        print(f"{'Model':<40} {'Incorrect':>10} {'Partial':>10} {'Correct':>10} {'Total':>10}")
        print("-" * 80)
        for label in x_labels:
            counts = all_model_data[label]['counts']
            print(f"{label[:38]:<40} {counts['incorrect']:>10} {counts['partial']:>10} "
                  f"{counts['correct']:>10} {counts['total']:>10}")

if __name__ == "__main__":
    plot_all_excel_files_single_graph()