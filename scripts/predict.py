import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. Load Data
df = pd.read_csv('../results_pipeline.csv')

# 2. Extract Means
df_means = df.groupby(['label', 'n_elements'])['sort_ms'].mean().reset_index()

# Define Models
def model_nlogn(N, a, b):
    return a * N * np.log(N) + b

def model_linear(N, a, b):
    return a * N + b

# Data containers
results = []

# --- OpenMP ---
# Fit to 100M, 250M, 500M
omp_data = df_means[df_means['label'] == 'openmp'].sort_values('n_elements')
N_train = omp_data['n_elements'].values[:-1] # First 3
y_train = omp_data['sort_ms'].values[:-1]
N_all = omp_data['n_elements'].values
y_all = omp_data['sort_ms'].values

popt_omp, _ = curve_fit(model_nlogn, N_train, y_train)
pred_omp = model_nlogn(N_all, *popt_omp)

for n, meas, pred in zip(N_all, y_all, pred_omp):
    results.append({'Paradigm': 'OpenMP', 'Size': n, 'Measured': meas, 'Predicted': pred})

# --- MPI ---
# Fit to 100M, 250M, 500M
mpi_data = df_means[df_means['label'] == 'mpi_sample_sort'].sort_values('n_elements')
N_train = mpi_data['n_elements'].values[:-1]
y_train = mpi_data['sort_ms'].values[:-1]
N_all = mpi_data['n_elements'].values
y_all = mpi_data['sort_ms'].values

# Using N log N fit for MPI as well (or linear + N log N, but N log N dominates/sufficient)
popt_mpi, _ = curve_fit(model_nlogn, N_train, y_train)
pred_mpi = model_nlogn(N_all, *popt_mpi)

for n, meas, pred in zip(N_all, y_all, pred_mpi):
    results.append({'Paradigm': 'MPI', 'Size': n, 'Measured': meas, 'Predicted': pred})

# --- CUDA ---
cuda_data = df_means[df_means['label'] == 'cuda'].sort_values('n_elements')
N_all = cuda_data['n_elements'].values
y_all = cuda_data['sort_ms'].values

# Split: 100M (In-Core) vs 250M+ (Out-of-Core)
# For 100M: Just use measured (perfect fit assumption for "In-Core base") or scaling
# For 250M, 500M: Fit linear model. Predict 250M, 500M, 1B.

# Out-of-core Fit (250M, 500M)
N_ooc_train = N_all[1:3] # 250M, 500M
y_ooc_train = y_all[1:3]
popt_cuda, _ = curve_fit(model_linear, N_ooc_train, y_ooc_train)

# In-core (100M) - Just take measured as 'model' for this distinct regime
pred_cuda = np.zeros_like(y_all)
pred_cuda[0] = y_all[0] # 100M
pred_cuda[1:] = model_linear(N_all[1:], *popt_cuda) # 250M, 500M, 1B

for n, meas, pred in zip(N_all, y_all, pred_cuda):
    results.append({'Paradigm': 'CUDA', 'Size': n, 'Measured': meas, 'Predicted': pred})

# Create DataFrame
res_df = pd.DataFrame(results)
res_df['Error (%)'] = abs(res_df['Measured'] - res_df['Predicted']) / res_df['Measured'] * 100
res_df['Size Label'] = res_df['Size'].map({100000000: '100M', 250000000: '250M', 500000000: '500M', 1000000000: '1B'})

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
paradigms = ['OpenMP', 'MPI', 'CUDA']
colors = {'Measured': '#e74c3c', 'Predicted': '#3498db'}

for i, p in enumerate(paradigms):
    ax = axes[i]
    data = res_df[res_df['Paradigm'] == p]
    
    x = np.arange(len(data))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, data['Predicted'], width, label='Predicted', color=colors['Predicted'], alpha=0.9, edgecolor='black')
    rects2 = ax.bar(x + width/2, data['Measured'], width, label='Measured', color=colors['Measured'], alpha=0.9, edgecolor='black')
    
    ax.set_title(p)
    ax.set_xticks(x)
    ax.set_xticklabels(data['Size Label'])
    ax.set_ylabel('Execution Time (ms)')
    if i == 0: ax.legend()
    
    # Log scale for CUDA might be needed? Or just linear is fine for each subplot scaling independently.
    # Independent scaling is better.
    
    # Add values on top? Maybe too crowded.
    
plt.tight_layout()
plt.savefig('all_sizes_pred_vs_meas.png')

# Output Table for LaTeX
# Pivot the table for better view? Or just list.
print(res_df[['Paradigm', 'Size Label', 'Predicted', 'Measured', 'Error (%)']].round(1).to_markdown(index=False))

# Generate LaTeX Code
latex_code = """
\\begin{table}[H]
  \\centering
  \\caption{Model Prediction vs Measurement across all Dataset Sizes}
  \\label{tab:full_validation}
  \\resizebox{\\textwidth}{!}{%
  \\begin{tabular}{llrrr}
    \\toprule
    \\textbf{Paradigm} & \\textbf{Size} & \\textbf{Predicted (ms)} & \\textbf{Measured (ms)} & \\textbf{Error (\\%)} \\\\ \\midrule
"""

for p in paradigms:
    data = res_df[res_df['Paradigm'] == p]
    latex_code += f"    \\multirow{{4}}{{*}}{{{p}}} \n"
    for _, row in data.iterrows():
        latex_code += f"    & {row['Size Label']} & {row['Predicted']:.0f} & {row['Measured']:.0f} & {row['Error (%)']:.2f}\\% \\\\\n"
    latex_code += "    \\midrule\n"

latex_code += """    \\bottomrule
  \\end{tabular}%
  }
\\end{table}
"""
print(latex_code)

# Recalculate predictions with regime separation for CUDA

# Data extraction
y_cuda_100 = df_means[(df_means['label'] == 'cuda') & (df_means['n_elements'] == 100000000)]['sort_ms'].values[0]
y_cuda_250 = df_means[(df_means['label'] == 'cuda') & (df_means['n_elements'] == 250000000)]['sort_ms'].values[0]
y_cuda_500 = df_means[(df_means['label'] == 'cuda') & (df_means['n_elements'] == 500000000)]['sort_ms'].values[0]
y_cuda_1b = df_means[(df_means['label'] == 'cuda') & (df_means['n_elements'] == 1000000000)]['sort_ms'].values[0]

# CUDA In-Core Model (Fit to 100M)
# T = k * N
k_in = y_cuda_100 / 100e6
pred_cuda_100 = y_cuda_100 # Exact fit
pred_cuda_250 = k_in * 250e6

# CUDA Out-of-Core Model (Fit to 500M)
# T = k * N
k_out = y_cuda_500 / 500e6
pred_cuda_500 = y_cuda_500 # Exact fit
pred_cuda_1b = k_out * 1000e6 # Linear scaling

# Measured values
meas_cuda = [y_cuda_100, y_cuda_250, y_cuda_500, y_cuda_1b]
pred_cuda = [pred_cuda_100, pred_cuda_250, pred_cuda_500, pred_cuda_1b]

# Update the results list
# Clear previous CUDA results
results = [r for r in results if r['Paradigm'] != 'CUDA']

sizes = [100000000, 250000000, 500000000, 1000000000]
for n, meas, pred in zip(sizes, meas_cuda, pred_cuda):
    results.append({'Paradigm': 'CUDA', 'Size': n, 'Measured': meas, 'Predicted': pred})

# Re-create DataFrame
res_df = pd.DataFrame(results)
res_df['Error (%)'] = abs(res_df['Measured'] - res_df['Predicted']) / res_df['Measured'] * 100
res_df['Size Label'] = res_df['Size'].map({100000000: '100M', 250000000: '250M', 500000000: '500M', 1000000000: '1B'})

# Plotting - Grouped Bar Chart by Size
# We want 4 groups on X axis (100, 250, 500, 1B)
# Within each group, 3 subgroups (OpenMP, MPI, CUDA)
# Within each subgroup, 2 bars (Pred, Meas)
# That's too complex.
# Better: 3 Subplots (Paradigms), X axis = Size.

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
paradigms = ['OpenMP', 'MPI', 'CUDA']
colors = {'Measured': '#e74c3c', 'Predicted': '#3498db'}

for i, p in enumerate(paradigms):
    ax = axes[i]
    data = res_df[res_df['Paradigm'] == p]
    
    x = np.arange(len(data))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, data['Predicted'], width, label='Predicted', color=colors['Predicted'], alpha=0.9, edgecolor='black')
    rects2 = ax.bar(x + width/2, data['Measured'], width, label='Measured', color=colors['Measured'], alpha=0.9, edgecolor='black')
    
    ax.set_title(p, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(data['Size Label'], fontsize=12)
    ax.set_ylabel('Execution Time (ms)', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    if i == 0: 
        ax.legend(fontsize=12)
        
    # Add error labels on top
    for idx, row in data.reset_index().iterrows():
        # height = max(row['Predicted'], row['Measured'])
        # ax.text(idx, height*1.05, f"{row['Error (%)']:.1f}%", ha='center', fontsize=9, color='black')
        pass # Too cluttered

plt.suptitle('Performance Model Validation: Predicted vs Measured (All Sizes)', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('all_sizes_validation_v3.png', dpi=300, bbox_inches='tight')

# Generate LaTeX Table Code
latex_code = """
\\begin{table}[H]
  \\centering
  \\caption{Model Prediction vs Measurement across all Dataset Sizes}
  \\label{tab:full_validation}
  \\resizebox{\\textwidth}{!}{%
  \\begin{tabular}{llrrr}
    \\toprule
    \\textbf{Paradigm} & \\textbf{Size} & \\textbf{Predicted (ms)} & \\textbf{Measured (ms)} & \\textbf{Error (\\%)} \\\\ \\midrule
"""

for p in paradigms:
    data = res_df[res_df['Paradigm'] == p]
    latex_code += f"    \\multirow{{4}}{{*}}{{{p}}} \n"
    for _, row in data.iterrows():
        latex_code += f"    & {row['Size Label']} & {row['Predicted']:.0f} & {row['Measured']:.0f} & {row['Error (%)']:.1f}\\% \\\\\n"
    if p != paradigms[-1]:
        latex_code += "    \\midrule\n"

latex_code += """    \\bottomrule
  \\end{tabular}%
  }
\\end{table}
"""
print(latex_code)