import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Load the datasets
print("Loading datasets...")
df_slm = pd.read_csv(r'C:\Users\Oscar Gonzalez\Desktop\Unicamp\Research\Finetuning\150 requirments\graph_data_final2.csv')      # SLM_netconfig (without RAG)
df_rag = pd.read_csv('llmdata_matched.csv')             # Zephyr-RAG results

# Check the shapes
print(f"Shape of SLM_netconfig (without RAG): {df_slm.shape}")
print(f"Shape of Zephyr-RAG: {df_rag.shape}")

# Use ALL requirements (don't trim)
# Make sure we have the same number of requirements
if len(df_slm) != len(df_rag):
    print(f"\nWarning: Different number of requirements!")
    print(f"SLM_netconfig has {len(df_slm)} requirements")
    print(f"Zephyr-RAG has {len(df_rag)} requirements")
    print(f"Using the minimum length for fair comparison: {min(len(df_slm), len(df_rag))}")
    min_length = min(len(df_slm), len(df_rag))
    df_slm = df_slm.iloc[:min_length].reset_index(drop=True)
    df_rag = df_rag.iloc[:min_length].reset_index(drop=True)
else:
    min_length = len(df_slm)
    print(f"\nBoth datasets have {min_length} requirements")

print(f"\nUsing {min_length} requirements for all graphs")

# X-axis values (requirement numbers from 1 to 150)
requirement_ids = np.arange(1, min_length + 1)

# Settings
font_size = 18
# Adjust tick positions to show every 10 requirements up to 150
xtick_positions = np.arange(0, min_length + 1, 10)

# Colors - Using SAME color scheme as the first code
color_original = 'royalblue'    # SLM_netconfig (without RAG) - matches LLM-NetCFG color
color_improved = 'darkorange'   # Zephyr-RAG - matches SLM_netconfig color

# === Graph 1: Total Time Comparison ===
plt.figure(figsize=(20, 8))

# Plot both datasets
plt.plot(requirement_ids, df_slm['total_duration_time'], 
         label='SLM_netconfig (without RAG)', color=color_original, linewidth=2, marker='s', markersize=3)
plt.plot(requirement_ids, df_rag['total_duration_time'], 
         label='Zephyr-RAG', color=color_improved, linewidth=2, marker='^', markersize=3)

plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Total Time (Minutes)', fontsize=font_size)
plt.xticks(xtick_positions, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.legend(fontsize=font_size, loc='upper left')
plt.grid(True, alpha=0.3)
plt.title(f'Total Time Comparison: SLM_netconfig vs Zephyr-RAG ({min_length} Requirements)', 
          fontsize=font_size+2, fontweight='bold')
plt.tight_layout()
plt.savefig('total_time_comparison_slm_vs_rag_full.png', dpi=300, bbox_inches='tight')
plt.show()

# === Graph 2: Complexity Score Comparison ===
plt.figure(figsize=(20, 8))

plt.plot(requirement_ids, df_slm['composite_total_score'], 
         label='SLM_netconfig (without RAG)', color=color_original, linewidth=2, marker='s', markersize=3)
plt.plot(requirement_ids, df_rag['composite_total_score'], 
         label='Zephyr-RAG', color=color_improved, linewidth=2, marker='^', markersize=3)

plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Complexity Score', fontsize=font_size)
plt.xticks(xtick_positions, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.legend(fontsize=font_size, loc='lower right')
plt.grid(True, alpha=0.3)
plt.title(f'Complexity Score Comparison: SLM_netconfig vs Zephyr-RAG ({min_length} Requirements)', 
          fontsize=font_size+2, fontweight='bold')
plt.tight_layout()
plt.savefig('complexity_score_comparison_slm_vs_rag_full.png', dpi=300, bbox_inches='tight')
plt.show()

# === Graph 3: Separate subplots for better comparison ===
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 14))

# Top subplot: Total Time
ax1.plot(requirement_ids, df_slm['total_duration_time'], 
         label='SLM_netconfig (without RAG)', color=color_original, linewidth=2, marker='s', markersize=2)
ax1.plot(requirement_ids, df_rag['total_duration_time'], 
         label='Zephyr-RAG', color=color_improved, linewidth=2, marker='^', markersize=2)
ax1.set_xlabel('Requirement Number', fontsize=font_size)
ax1.set_ylabel('Total Time (Minutes)', fontsize=font_size)
ax1.set_xticks(xtick_positions)
ax1.legend(fontsize=font_size-2, loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.set_title('Total Time Comparison', fontsize=font_size, fontweight='bold')

# Bottom subplot: Complexity Score
ax2.plot(requirement_ids, df_slm['composite_total_score'], 
         label='SLM_netconfig (without RAG)', color=color_original, linewidth=2, marker='s', markersize=2)
ax2.plot(requirement_ids, df_rag['composite_total_score'], 
         label='Zephyr-RAG', color=color_improved, linewidth=2, marker='^', markersize=2)
ax2.set_xlabel('Requirement Number', fontsize=font_size)
ax2.set_ylabel('Complexity Score', fontsize=font_size)
ax2.set_xticks(xtick_positions)
ax2.legend(fontsize=font_size-2, loc='lower right')
ax2.grid(True, alpha=0.3)
ax2.set_title('Complexity Score Comparison', fontsize=font_size, fontweight='bold')

plt.suptitle(f'Performance Comparison: SLM_netconfig vs Zephyr-RAG ({min_length} Requirements)', 
             fontsize=font_size+4, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('combined_comparison_slm_vs_rag_full.png', dpi=300, bbox_inches='tight')
plt.show()

# === Graph 4: Bar plot of average values ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Calculate averages
avg_time_slm = df_slm['total_duration_time'].mean()
avg_time_rag = df_rag['total_duration_time'].mean()

avg_score_slm = df_slm['composite_total_score'].mean()
avg_score_rag = df_rag['composite_total_score'].mean()

# Bar plot for average total time
models = ['SLM_netconfig\n(without RAG)', 'Zephyr-RAG']
time_values = [avg_time_slm, avg_time_rag]

bars1 = ax1.bar(models, time_values, color=[color_original, color_improved], edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Average Total Time (Minutes)', fontsize=font_size)
ax1.set_title('Average Total Time by Model', fontsize=font_size, fontweight='bold')
ax1.tick_params(axis='x', labelsize=font_size-2)
ax1.tick_params(axis='y', labelsize=font_size-2)
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars1, time_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'{value:.1f}', ha='center', va='bottom', fontsize=font_size-2, fontweight='bold')

# Bar plot for average composite score
score_values = [avg_score_slm, avg_score_rag]
bars2 = ax2.bar(models, score_values, color=[color_original, color_improved], edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Average Complexity Score', fontsize=font_size)
ax2.set_title('Average Complexity Score by Model', fontsize=font_size, fontweight='bold')
ax2.tick_params(axis='x', labelsize=font_size-2)
ax2.tick_params(axis='y', labelsize=font_size-2)
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars2, score_values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontsize=font_size-2, fontweight='bold')

plt.suptitle(f'Average Performance Comparison ({min_length} Requirements)', 
             fontsize=font_size+4, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('average_comparison_slm_vs_rag_full.png', dpi=300, bbox_inches='tight')
plt.show()

# === Graph 5: Box plot comparison ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Box plot for total duration time
data_to_plot = [df_slm['total_duration_time'], df_rag['total_duration_time']]
bp1 = ax1.boxplot(data_to_plot, labels=['SLM_netconfig\n(without RAG)', 'Zephyr-RAG'], patch_artist=True)
bp1['boxes'][0].set_facecolor(color_original)
bp1['boxes'][1].set_facecolor(color_improved)
ax1.set_ylabel('Total Time (Minutes)', fontsize=font_size)
ax1.set_title('Total Duration Time Comparison', fontsize=font_size)
ax1.tick_params(axis='both', labelsize=font_size-2)
ax1.grid(True, alpha=0.3)

# Box plot for composite score
data_to_plot2 = [df_slm['composite_total_score'], df_rag['composite_total_score']]
bp2 = ax2.boxplot(data_to_plot2, labels=['SLM_netconfig\n(without RAG)', 'Zephyr-RAG'], patch_artist=True)
bp2['boxes'][0].set_facecolor(color_original)
bp2['boxes'][1].set_facecolor(color_improved)
ax2.set_ylabel('Complexity Score', fontsize=font_size)
ax2.set_title('Complexity Score Comparison', fontsize=font_size)
ax2.tick_params(axis='both', labelsize=font_size-2)
ax2.grid(True, alpha=0.3)

plt.suptitle(f'Distribution Comparison ({min_length} Requirements)', 
             fontsize=font_size+2, fontweight='bold')
plt.tight_layout()
plt.savefig('boxplot_comparison_slm_vs_rag.png', dpi=300, bbox_inches='tight')
plt.show()

# Print summary statistics
print("\n" + "="*80)
print(f"SUMMARY STATISTICS (Based on {min_length} Requirements)")
print("="*80)

print("\nSLM_netconfig (without RAG):")
print(f"  Total Time - Mean: {avg_time_slm:.2f} min, Std: {df_slm['total_duration_time'].std():.2f} min")
print(f"  Total Time - Median: {df_slm['total_duration_time'].median():.2f} min")
print(f"  Total Time - Min: {df_slm['total_duration_time'].min():.2f} min, Max: {df_slm['total_duration_time'].max():.2f} min")
print(f"  Complexity Score - Mean: {avg_score_slm:.4f}, Std: {df_slm['composite_total_score'].std():.4f}")
print(f"  Complexity Score - Min: {df_slm['composite_total_score'].min():.4f}, Max: {df_slm['composite_total_score'].max():.4f}")

print("\nZephyr-RAG:")
print(f"  Total Time - Mean: {avg_time_rag:.2f} min, Std: {df_rag['total_duration_time'].std():.2f} min")
print(f"  Total Time - Median: {df_rag['total_duration_time'].median():.2f} min")
print(f"  Total Time - Min: {df_rag['total_duration_time'].min():.2f} min, Max: {df_rag['total_duration_time'].max():.2f} min")
print(f"  Complexity Score - Mean: {avg_score_rag:.4f}, Std: {df_rag['composite_total_score'].std():.4f}")
print(f"  Complexity Score - Min: {df_rag['composite_total_score'].min():.4f}, Max: {df_rag['composite_total_score'].max():.4f}")

# Calculate improvements
print("\n" + "="*80)
print("IMPROVEMENT ANALYSIS")
print("="*80)

time_improvement = ((avg_time_slm - avg_time_rag) / avg_time_slm) * 100
score_improvement = ((avg_score_rag - avg_score_slm) / avg_score_slm) * 100

print(f"\nZephyr-RAG compared to SLM_netconfig (without RAG):")
print(f"  Time Reduction: {time_improvement:.1f}% {'(Better ✅)' if time_improvement > 0 else '(Worse ❌)'}")
print(f"  Score Improvement: {score_improvement:.1f}% {'(Better ✅)' if score_improvement > 0 else '(Worse ❌)'}")

# Statistical analysis
print("\n" + "="*80)
print("STATISTICAL ANALYSIS")
print("="*80)

# T-test for total time
t_stat_time, p_value_time = stats.ttest_ind(df_slm['total_duration_time'], df_rag['total_duration_time'])
print(f"\nTotal Time Comparison:")
print(f"  T-statistic: {t_stat_time:.3f}")
print(f"  P-value: {p_value_time:.4f}")
if p_value_time < 0.05:
    print("  ✓ Significant difference (p < 0.05)")
else:
    print("  ✗ No significant difference (p >= 0.05)")

# T-test for complexity score
t_stat_score, p_value_score = stats.ttest_ind(df_slm['composite_total_score'], df_rag['composite_total_score'])
print(f"\nComplexity Score Comparison:")
print(f"  T-statistic: {t_stat_score:.3f}")
print(f"  P-value: {p_value_score:.4f}")
if p_value_score < 0.05:
    print("  ✓ Significant difference (p < 0.05)")
else:
    print("  ✗ No significant difference (p >= 0.05)")

print("\n" + "="*80)
print("FILES GENERATED:")
print("="*80)
print("1. total_time_comparison_slm_vs_rag_full.png - Total time comparison line plot")
print("2. complexity_score_comparison_slm_vs_rag_full.png - Complexity score comparison line plot")
print("3. combined_comparison_slm_vs_rag_full.png - Combined subplots")
print("4. average_comparison_slm_vs_rag_full.png - Bar plots of averages")
print("5. boxplot_comparison_slm_vs_rag.png - Box plots comparison")