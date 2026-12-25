import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the datasets
df_final = pd.read_csv('graph_data_final.csv')
df_initial = pd.read_csv('graph_data.csv')

# Requirement numbers
requirement_ids_final = np.arange(1, len(df_final) + 1)
requirement_ids_initial = np.arange(1, len(df_initial) + 1)

# Settings
complexity_color = 'blue'
time_color = 'skyblue'
font_size = 18
bar_width = 0.8
xtick_positions_final = np.arange(0, len(df_final) + 1, 10)
xtick_positions_initial = np.arange(0, len(df_initial) + 1, 10)

# === FINAL DATA: Translation Time ===
plt.figure(figsize=(14, 6))
plt.bar(requirement_ids_final, df_final['total_duration_time'], width=bar_width, color=time_color, alpha=0.6)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Total Time (Minutes)', fontsize=font_size)
plt.xticks(xtick_positions_final, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.tight_layout()
plt.show()

# === FINAL DATA: Complexity ===
plt.figure(figsize=(14, 6))
plt.scatter(requirement_ids_final, df_final['composite_total_score'], color=complexity_color)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Complexity Score', fontsize=font_size)
plt.xticks(xtick_positions_final, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.tight_layout()
plt.show()

# === INITIAL DATA: Translation Time ===
plt.figure(figsize=(14, 6))
plt.bar(requirement_ids_initial, df_initial['total_duration_time'], width=bar_width, color=time_color, alpha=0.6)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Total Time (Minutes)', fontsize=font_size)
plt.xticks(xtick_positions_initial, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.tight_layout()
plt.show()

# === INITIAL DATA: Complexity ===
plt.figure(figsize=(14, 6))
plt.scatter(requirement_ids_initial, df_initial['composite_total_score'], color=complexity_color)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Complexity Score', fontsize=font_size)
plt.xticks(xtick_positions_initial, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.tight_layout()
plt.show()
