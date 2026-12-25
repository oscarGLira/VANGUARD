import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the datasets
df_final = pd.read_csv('graph_data_final.csv')
df_initial = pd.read_csv('graph_data.csv')

# Group by Type and calculate mean values
all_types = [1, 2, 3, 4]
grouped_final = df_final.groupby('Type').agg({'composite_total_score': 'mean', 'total_duration_time': 'mean'}).reindex(all_types)
grouped_initial = df_initial.groupby('Type').agg({'composite_total_score': 'mean', 'total_duration_time': 'mean'}).reindex(all_types)

# Set up the plot
fig, ax1 = plt.subplots(figsize=(10, 6))
index = np.arange(len(all_types))
bar_width = 0.35

# Plot complexity bars
bars1 = ax1.bar(index - bar_width/2, grouped_final['composite_total_score'], bar_width, label='Final Data (Complexity)', color='skyblue')
bars2 = ax1.bar(index + bar_width/2, grouped_initial['composite_total_score'], bar_width, label='Initial Data (Complexity)', color='orange')

ax1.set_xlabel('Requirement Type')
ax1.set_ylabel('Complexity Score')
ax1.set_title('Comparison of Complexity and Total Time by Requirement Type')
ax1.set_xticks(index)
ax1.set_xticklabels(all_types)

# Create secondary axis for total time
ax2 = ax1.twinx()

# Plot total time as bars with a different color (on the secondary y-axis)
bars3 = ax2.bar(index - bar_width/2, grouped_final['total_duration_time'], bar_width, label='Final Data (Time)', color='red', alpha=0.5)
bars4 = ax2.bar(index + bar_width/2, grouped_initial['total_duration_time'], bar_width, label='Initial Data (Time)', color='blue', alpha=0.5)

ax2.set_ylabel('Total Time (Minutes)')

# Legends
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()