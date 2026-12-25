import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the datasets
df_final = pd.read_csv('graph_data_final.csv')
df_initial = pd.read_csv('graph_data.csv')

# Requirement numbers
requirement_ids_final = np.arange(1, len(df_final) + 1)
requirement_ids_initial = np.arange(1, len(df_initial) + 1)

# Shared colors
complexity_color = 'skyblue'
time_color = 'red'
time_alpha = 0.4

# === Final Data Plot ===
fig, ax1 = plt.subplots(figsize=(14, 6))
index = np.arange(len(requirement_ids_final))
bar_width = 0.35

bars1 = ax1.bar(index, df_final['composite_total_score'], bar_width, label='Complexity', color=complexity_color)
ax1.set_xlabel('Requirement Number')
ax1.set_ylabel('Complexity Score', color=complexity_color)
ax1.set_title('Final Data: Complexity and Total Time per Requirement')
ax1.set_xticks(index)
ax1.set_xticklabels(requirement_ids_final)
ax1.tick_params(axis='y', labelcolor=complexity_color)

# Secondary axis for time
ax2 = ax1.twinx()
bars2 = ax2.bar(index, df_final['total_duration_time'], bar_width, label='Total Time', color=time_color, alpha=time_alpha)
ax2.set_ylabel('Total Time (Minutes)', color=time_color)
ax2.tick_params(axis='y', labelcolor=time_color)

plt.tight_layout()
plt.show()

# === Initial Data Plot ===
fig, ax1 = plt.subplots(figsize=(14, 6))
index = np.arange(len(requirement_ids_initial))

bars1 = ax1.bar(index, df_initial['composite_total_score'], bar_width, label='Complexity', color=complexity_color)
ax1.set_xlabel('Requirement Number')
ax1.set_ylabel('Complexity Score', color=complexity_color)
ax1.set_title('Initial Data: Complexity and Total Time per Requirement')
ax1.set_xticks(index)
ax1.set_xticklabels(requirement_ids_initial)
ax1.tick_params(axis='y', labelcolor=complexity_color)

# Secondary axis for time
ax2 = ax1.twinx()
bars2 = ax2.bar(index, df_initial['total_duration_time'], bar_width, label='Total Time', color=time_color, alpha=time_alpha)
ax2.set_ylabel('Total Time (Minutes)', color=time_color)
ax2.tick_params(axis='y', labelcolor=time_color)

plt.tight_layout()
plt.show()
