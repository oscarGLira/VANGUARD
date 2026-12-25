import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the datasets
df_final = pd.read_csv('graph_data_final.csv')
df_initial = pd.read_csv('graph_data.csv')

# Requirement numbers
requirement_ids_final = np.arange(1, len(df_final) + 1)
requirement_ids_initial = np.arange(1, len(df_initial) + 1)

# Updated colors
complexity_color = 'blue'
time_color = 'skyblue'
time_alpha = 0.4
font_size = 18
bar_width = 0.8

xtick_positions = np.arange(0, 91, 10)

# === Final Data Plot ===
fig, ax1 = plt.subplots(figsize=(14, 6))
index = np.arange(len(requirement_ids_final))

# Total Time as bars on ax1
bars = ax1.bar(index, df_final['total_duration_time'], bar_width, label='Total Time', color=time_color, alpha=time_alpha)
ax1.set_ylabel('Total Time (Minutes)', color=time_color, fontsize=font_size)
ax1.tick_params(axis='y', labelcolor=time_color, labelsize=font_size)

# Secondary Y-axis for Complexity
ax2 = ax1.twinx()
scatter = ax2.scatter(index, df_final['composite_total_score'], color=complexity_color, label='Complexity', zorder=5)
ax2.set_ylabel('Complexity Score', color=complexity_color, fontsize=font_size)
ax2.tick_params(axis='y', labelcolor=complexity_color, labelsize=font_size)

# X-axis
ax1.set_xticks(xtick_positions)
ax1.set_xticklabels(xtick_positions, fontsize=font_size)
ax1.set_xlabel('Requirement Number', fontsize=font_size)
ax1.set_title('Final Data: Complexity and Total Time per Requirement', fontsize=font_size)
ax1.tick_params(axis='x', labelsize=font_size)

# Legend
ax1.legend(['Total Time'], loc='upper left', fontsize=font_size)
ax2.legend(['Complexity'], loc='upper left', bbox_to_anchor=(0, 0.88), fontsize=font_size)

fig.tight_layout()
plt.show()

# === Initial Data Plot ===
fig, ax1 = plt.subplots(figsize=(14, 6))
index = np.arange(len(requirement_ids_initial))

# Total Time as bars on ax1
bars = ax1.bar(index, df_initial['total_duration_time'], bar_width, label='Total Time', color=time_color, alpha=time_alpha)
ax1.set_ylabel('Total Time (Minutes)', color=time_color, fontsize=font_size)
ax1.tick_params(axis='y', labelcolor=time_color, labelsize=font_size)

# Secondary Y-axis for Complexity
ax2 = ax1.twinx()
scatter = ax2.scatter(index, df_initial['composite_total_score'], color=complexity_color, label='Complexity', zorder=5)
ax2.set_ylabel('Complexity Score', color=complexity_color, fontsize=font_size)
ax2.tick_params(axis='y', labelcolor=complexity_color, labelsize=font_size)

# X-axis
ax1.set_xticks(xtick_positions)
ax1.set_xticklabels(xtick_positions, fontsize=font_size)
ax1.set_xlabel('Requirement Number', fontsize=font_size)
ax1.set_title('Initial Data: Complexity and Total Time per Requirement', fontsize=font_size)
ax1.tick_params(axis='x', labelsize=font_size)

# Legend
ax1.legend(['Total Time'], loc='upper left', fontsize=font_size)
ax2.legend(['Complexity'], loc='upper left', bbox_to_anchor=(0, 0.88), fontsize=font_size)

fig.tight_layout()
plt.show()
