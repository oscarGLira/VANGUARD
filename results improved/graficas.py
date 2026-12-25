import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# ==================== CONFIGURATION ====================
# Single file to process - UPDATE THIS PATH TO YOUR ACTUAL FILE
INPUT_FILE = r"C:\Users\Oscar Gonzalez\Desktop\Unicamp\Research\RAG\results improved\rag_syntax_format_configuration.xlsx"

# Output directory (same as input file)
OUTPUT_DIR = os.path.dirname(INPUT_FILE)

# Colors for different evaluation types
colors = {
    "Incorrect": "#FF6F61",      # Coral red
    "Partially Correct": "#4292d0",  # Blue
    "Correct": "#00599e"         # Dark Blue
}

# Evaluation columns in the file
EVALUATION_COLUMNS = ['Syntax', 'Format', 'Configuration']

# ==================== DATA LOADING ====================

def load_file(filepath):
    """Load the file (supports CSV and Excel formats)."""
    print(f"\n{'='*60}")
    print(f"Loading file: {os.path.basename(filepath)}")
    print('='*60)
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    
    try:
        # Check file extension
        file_ext = os.path.splitext(filepath)[1].lower()
        
        if file_ext == '.xlsx':
            # Load Excel file
            print("  Detected Excel file (.xlsx)")
            data = pd.read_excel(filepath)
        elif file_ext == '.csv':
            # Load CSV file
            print("  Detected CSV file")
            try:
                data = pd.read_csv(filepath)
                # Check if it's semicolon-separated
                if len(data.columns) == 1 and ';' in str(data.iloc[0, 0]):
                    print("  Detected semicolon delimiter, reparsing...")
                    data = pd.read_csv(filepath, delimiter=';')
            except:
                data = pd.read_csv(filepath, encoding='latin1')
        else:
            print(f"❌ Unsupported file type: {file_ext}")
            return None
        
        # Clean column names
        data.columns = [col.strip() for col in data.columns]
        
        print(f"  ✓ Loaded {len(data)} rows")
        print(f"  Columns found: {list(data.columns)}")
        
        # Convert evaluation columns to numeric
        for col in EVALUATION_COLUMNS:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0).astype(int)
                print(f"  ✓ {col} column: {data[col].nunique()} unique values ({sorted(data[col].unique())})")
        
        return data
    
    except Exception as e:
        print(f"❌ Error loading file: {str(e)}")
        return None

def calculate_scores(data, eval_column):
    """Calculate percentages for a given evaluation column."""
    total = len(data)
    
    # Count scores (1=Correct, 0=Partially Correct, -1=Incorrect)
    scores = data[eval_column].value_counts()
    
    correct = scores.get(1, 0)
    partial = scores.get(0, 0)
    incorrect = scores.get(-1, 0)
    
    # Calculate percentages
    correct_pct = (correct / total) * 100
    partial_pct = (partial / total) * 100
    incorrect_pct = (incorrect / total) * 100
    
    return {
        'correct': correct,
        'partial': partial,
        'incorrect': incorrect,
        'total': total,
        'correct_pct': correct_pct,
        'partial_pct': partial_pct,
        'incorrect_pct': incorrect_pct
    }

# ==================== PLOTTING ====================

def create_stacked_bar_chart(scores_data, eval_type, model_name):
    """Create a stacked bar chart for a single evaluation type."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Data for plotting
    incorrect = scores_data['incorrect_pct']
    partial = scores_data['partial_pct']
    correct = scores_data['correct_pct']
    total_samples = scores_data['total']
    
    # Create bar
    bar_width = 0.6
    
    # Plot Incorrect (bottom)
    ax.bar(0, incorrect, width=bar_width, 
           label=f"Incorrect ({scores_data['incorrect']} samples)", 
           color=colors["Incorrect"], edgecolor='black', linewidth=1)
    
    # Plot Partially Correct (middle)
    ax.bar(0, partial, width=bar_width, 
           label=f"Partially Correct ({scores_data['partial']} samples)", 
           color=colors["Partially Correct"], 
           bottom=incorrect, edgecolor='black', linewidth=1)
    
    # Plot Correct (top)
    ax.bar(0, correct, width=bar_width, 
           label=f"Correct ({scores_data['correct']} samples)", 
           color=colors["Correct"], 
           bottom=incorrect + partial, edgecolor='black', linewidth=1)
    
    # Add percentage labels on bars
    y_offset = 0
    
    # Label for incorrect (if > 5%)
    if incorrect > 5:
        ax.text(0, incorrect/2, f'{incorrect:.1f}%', 
               ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    y_offset += incorrect
    
    # Label for partial (if > 5%)
    if partial > 5:
        ax.text(0, y_offset + partial/2, f'{partial:.1f}%', 
               ha='center', va='center', fontsize=12, fontweight='bold', color='black')
    y_offset += partial
    
    # Label for correct (if > 5%)
    if correct > 5:
        ax.text(0, y_offset + correct/2, f'{correct:.1f}%', 
               ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    
    # Formatting
    ax.set_xticks([0])
    ax.set_xticklabels([model_name], fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'{eval_type} Evaluation Results\n(Total Samples: {total_samples})', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Add legend
    ax.legend(title='Score', fontsize=10, title_fontsize=11, 
             loc='upper right', framealpha=0.9)
    
    # Add grid
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Set y-axis limit
    ax.set_ylim(0, 100)
    
    # Add horizontal line at 50% for reference
    ax.axhline(y=50, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    
    return fig

def create_radar_chart(all_scores, model_name):
    """Create a radar chart comparing all three evaluation metrics."""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
    
    # Metrics to display
    metrics = ['Syntax', 'Format', 'Configuration']
    
    # Get correct percentages for each metric
    values = [all_scores[m]['correct_pct'] for m in metrics if m in all_scores]
    metrics = [m for m in metrics if m in all_scores]
    
    if len(values) < 3:
        print(f"  Warning: Not enough metrics for radar chart (found {len(values)})")
        plt.close(fig)
        return None
    
    # Close the loop (repeat first value at the end)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    
    # Plot
    ax.plot(angles, values, 'o-', linewidth=2, color=colors["Correct"], label='Correct %')
    ax.fill(angles, values, alpha=0.25, color=colors["Correct"])
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')
    
    # Set y-axis limits
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=9)
    
    # Add grid
    ax.grid(True)
    
    # Title
    ax.set_title(f'{model_name} - Performance Overview\n(Correct % by Category)', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Add value labels at each point
    for angle, value, metric in zip(angles[:-1], values[:-1], metrics):
        ax.text(angle, value + 5, f'{value:.1f}%', 
               ha='center', va='center', fontsize=10, fontweight='bold')
    
    return fig

def create_grouped_bar_chart(all_scores, model_name):
    """Create a grouped bar chart showing all three metrics together."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = [m for m in ['Syntax', 'Format', 'Configuration'] if m in all_scores]
    categories = ['Correct', 'Partially Correct', 'Incorrect']
    category_colors = [colors["Correct"], colors["Partially Correct"], colors["Incorrect"]]
    
    x = np.arange(len(metrics))
    bar_width = 0.25
    
    # Plot bars for each category
    for i, (category, color) in enumerate(zip(categories, category_colors)):
        values = []
        for metric in metrics:
            if category == 'Correct':
                values.append(all_scores[metric]['correct_pct'])
            elif category == 'Partially Correct':
                values.append(all_scores[metric]['partial_pct'])
            else:
                values.append(all_scores[metric]['incorrect_pct'])
        
        offset = (i - 1) * bar_width
        bars = ax.bar(x + offset, values, bar_width, label=category, color=color, edgecolor='black')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            if val > 5:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                       f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Formatting
    ax.set_xlabel('Evaluation Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} - Detailed Evaluation Results', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_ylim(0, 100)
    
    return fig

# ==================== SUMMARY REPORT ====================

def print_summary_report(all_scores):
    """Print a formatted summary report."""
    print("\n" + "="*70)
    print("SUMMARY REPORT")
    print("="*70)
    
    print(f"\n{'Metric':<15} {'Correct':<12} {'Partial':<12} {'Incorrect':<12} {'Total':<10}")
    print("-" * 70)
    
    for metric, scores in all_scores.items():
        print(f"{metric:<15} "
              f"{scores['correct']:>3} ({scores['correct_pct']:>5.1f}%)   "
              f"{scores['partial']:>3} ({scores['partial_pct']:>5.1f}%)   "
              f"{scores['incorrect']:>3} ({scores['incorrect_pct']:>5.1f}%)   "
              f"{scores['total']:>3}")
    
    print("-" * 70)
    
    # Calculate overall average
    avg_correct = sum(scores['correct_pct'] for scores in all_scores.values()) / len(all_scores)
    avg_partial = sum(scores['partial_pct'] for scores in all_scores.values()) / len(all_scores)
    avg_incorrect = sum(scores['incorrect_pct'] for scores in all_scores.values()) / len(all_scores)
    
    print(f"\n{'AVERAGE':<15} "
          f"{'':>3} ({avg_correct:>5.1f}%)   "
          f"{'':>3} ({avg_partial:>5.1f}%)   "
          f"{'':>3} ({avg_incorrect:>5.1f}%)   ")
    
    print("\n" + "="*70)
    print("SCORING LEGEND:")
    print("  • 1  = Correct")
    print("  • 0  = Partially Correct")
    print("  • -1 = Incorrect")
    print("="*70)

# ==================== MAIN FUNCTION ====================

def process_single_file():
    """Process a single file and generate graphs."""
    
    print("\n" + "="*70)
    print("SINGLE FILE EVALUATION GRAPH GENERATOR")
    print("="*70)
    
    # Load the data
    data = load_file(INPUT_FILE)
    if data is None:
        return
    
    # Model name (from filename)
    model_name = os.path.splitext(os.path.basename(INPUT_FILE))[0]
    model_name = model_name.replace('_', ' ').title()
    
    print(f"\n📊 Processing model: {model_name}")
    
    # Calculate scores for each evaluation type
    all_scores = {}
    for eval_type in EVALUATION_COLUMNS:
        if eval_type in data.columns:
            all_scores[eval_type] = calculate_scores(data, eval_type)
            print(f"\n{eval_type} Results:")
            print(f"  ✓ Correct: {all_scores[eval_type]['correct']} ({all_scores[eval_type]['correct_pct']:.1f}%)")
            print(f"  ⚠ Partial: {all_scores[eval_type]['partial']} ({all_scores[eval_type]['partial_pct']:.1f}%)")
            print(f"  ✗ Incorrect: {all_scores[eval_type]['incorrect']} ({all_scores[eval_type]['incorrect_pct']:.1f}%)")
    
    # Print summary report
    print_summary_report(all_scores)
    
    # Generate and save graphs
    print(f"\n📈 Generating graphs...")
    
    graphs_created = []
    
    # 1. Create individual stacked bar charts for each metric
    for eval_type in all_scores.keys():
        fig = create_stacked_bar_chart(all_scores[eval_type], eval_type, model_name)
        output_path = os.path.join(OUTPUT_DIR, f"{model_name}_{eval_type}_stacked_bar.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        graphs_created.append(output_path)
        print(f"  ✓ Saved: {os.path.basename(output_path)}")
    
    # 2. Create grouped bar chart (all metrics together)
    if len(all_scores) >= 1:
        fig = create_grouped_bar_chart(all_scores, model_name)
        output_path = os.path.join(OUTPUT_DIR, f"{model_name}_grouped_bars.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        graphs_created.append(output_path)
        print(f"  ✓ Saved: {os.path.basename(output_path)}")
    
    # 3. Create radar chart
    if len(all_scores) >= 1:
        fig = create_radar_chart(all_scores, model_name)
        if fig:
            output_path = os.path.join(OUTPUT_DIR, f"{model_name}_radar_chart.png")
            fig.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            graphs_created.append(output_path)
            print(f"  ✓ Saved: {os.path.basename(output_path)}")
    
    # 4. Create summary CSV
    summary_data = []
    for metric, scores in all_scores.items():
        summary_data.append({
            'Metric': metric,
            'Correct_Count': scores['correct'],
            'Partial_Count': scores['partial'],
            'Incorrect_Count': scores['incorrect'],
            'Correct_Percent': round(scores['correct_pct'], 2),
            'Partial_Percent': round(scores['partial_pct'], 2),
            'Incorrect_Percent': round(scores['incorrect_pct'], 2),
            'Total_Samples': scores['total']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(OUTPUT_DIR, f"{model_name}_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    graphs_created.append(summary_path)
    print(f"  ✓ Saved: {os.path.basename(summary_path)}")
    
    # Print completion message
    print("\n" + "="*70)
    print("✅ PROCESSING COMPLETE!")
    print("="*70)
    print(f"\n📁 Output directory: {OUTPUT_DIR}")
    print(f"\n📊 Generated files ({len(graphs_created)}):")
    for file in graphs_created:
        print(f"  • {os.path.basename(file)}")
    print("\n" + "="*70)
    
    # Show the grouped bar chart (most informative)
    fig = create_grouped_bar_chart(all_scores, model_name)
    plt.show()

# ==================== RUN ====================

if __name__ == "__main__":
    process_single_file()