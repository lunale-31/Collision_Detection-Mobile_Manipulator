# 7. Plot joint vs torque to inspect visually
# plots_dir = "torque_plots"
# os.makedirs(plots_dir, exist_ok=True)

# joint_cols = ['joint1_torque', 'joint2_torque', 'joint3_torque',
#               'joint4_torque', 'joint5_torque', 'joint6_torque']

# for idx, f in enumerate(file_paths):
#     df = pd.read_csv(f)
#     time = (df['timestamp_ms'] - df['timestamp_ms'].iloc[0]) / 1000
#     label = attributes_df.loc[idx, 'cluster_label']
#     filename = os.path.basename(f)

#     fig, axes = plt.subplots(3, 2, figsize=(15, 10))
#     axes = axes.flatten()

#     for i, col in enumerate(joint_cols):
#         ax = axes[i]
#         ax.plot(time, df[col], color='steelblue')
        
#         # Mark max and min
#         ax.plot(time[df[col].idxmax()], df[col].max(), 'r*', markersize=10)
#         ax.plot(time[df[col].idxmin()], df[col].min(), 'b*', markersize=10)
        
#         ax.set_title(col)
#         ax.set_xlabel("Time (s)")
#         ax.set_ylabel("Torque")
#         ax.grid(True)

#     fig.suptitle(f"{filename} | Label: {label}", fontsize=14)
#     plt.tight_layout()
    
#     plot_path = os.path.join(plots_dir, filename.replace('.csv','') + "_torque.png")
#     plt.savefig(plot_path, dpi=120)
#     plt.close()
    
#     print(f"Saved: {plot_path}")