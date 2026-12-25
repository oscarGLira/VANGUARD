import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the datasets
df_final = pd.read_csv('graph_data_final.csv')      # LLM-NetCFG++
df_initial = pd.read_csv('graph_data.csv')          # LLM-NetCFG

# X-axis values
requirement_ids = np.arange(1, len(df_final) + 1)

# Settings
font_size = 18
xtick_positions = np.arange(0, len(df_final) + 1, 10)

# Colors
color_llm = 'royalblue'       # LLM-NetCFG
color_llmpp = 'darkorange'    # LLM-NetCFG++

# === Graph 1: Translation Time ===
plt.figure(figsize=(14, 6))
plt.plot(requirement_ids, df_initial['total_duration_time'], label='LLM-NetCFG', color=color_llm, linewidth=2)
plt.plot(requirement_ids, df_final['total_duration_time'], label='SLM_netconfig', color=color_llmpp, linewidth=2)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Total Time (Minutes)', fontsize=font_size)
plt.xticks(xtick_positions, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.legend(fontsize=font_size)
plt.tight_layout()
plt.show()

# === Graph 2: Complexity Score ===
plt.figure(figsize=(14, 6))
plt.plot(requirement_ids, df_initial['composite_total_score'], label='LLM-NetCFG', color=color_llm, linewidth=2)
plt.plot(requirement_ids, df_final['composite_total_score'], label='SLM_netconfig', color=color_llmpp, linewidth=2)
plt.xlabel('Requirement Number', fontsize=font_size)
plt.ylabel('Complexity Score', fontsize=font_size)
plt.xticks(xtick_positions, fontsize=font_size)
plt.yticks(fontsize=font_size)
plt.legend(fontsize=font_size)
plt.tight_layout()
plt.show()
