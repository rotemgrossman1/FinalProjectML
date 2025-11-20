import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np  # For log transformation
import zipfile  # For extracting the zip file

# Define the directory paths
script_dir = os.path.dirname(os.path.abspath(__file__))  # Get the script's directory
qc_dir = os.path.join(script_dir, 'QC')  # Directory where the plots will be saved
os.makedirs(qc_dir, exist_ok=True)  # Create the QC directory if it doesn't exist

# Define file paths
non_filtered_cas_offinder_file = os.path.join(script_dir, 'cas_offinder_output_4.zip')
filtered_cas_offinder_file = os.path.join(qc_dir, 'filtered_cas_offinder.csv')
non_filtered_changeseq_file = os.path.join(script_dir, 'changeseq_final_results.xlsx')
filtered_changeseq_file = os.path.join(qc_dir, 'filtered_changeseq_results.csv')

# Extract the zip file
with zipfile.ZipFile(non_filtered_cas_offinder_file, 'r') as zip_ref:
    zip_ref.extractall(qc_dir)

# Read the Cas-OFFinder TXT file with specified column names
cas_offinder_txt_file = os.path.join(qc_dir, 'cas_offinder_output_4.txt')  # Adjust file name if necessary
cas_offinder_columns = ['target', 'chrom', 'chromStart', 'offtarget_sequence', 'strand', 'distance', 'name']
non_filtered_cas_offinder_df = pd.read_csv(cas_offinder_txt_file, sep='\t', names=cas_offinder_columns)

# Read the other files into DataFrames
filtered_cas_offinder_df = pd.read_csv(filtered_cas_offinder_file)
non_filtered_changeseq_df = pd.read_excel(non_filtered_changeseq_file)
filtered_changeseq_df = pd.read_csv(filtered_changeseq_file)

# Ensure column names are stripped of whitespace
non_filtered_cas_offinder_df.columns = non_filtered_cas_offinder_df.columns.str.strip()
filtered_cas_offinder_df.columns = filtered_cas_offinder_df.columns.str.strip()
non_filtered_changeseq_df.columns = non_filtered_changeseq_df.columns.str.strip()
filtered_changeseq_df.columns = filtered_changeseq_df.columns.str.strip()

# Convert 'CHANGEseq_reads' to numeric (handling float and integer values)
for df in [non_filtered_changeseq_df, filtered_changeseq_df]:
    df['CHANGEseq_reads'] = pd.to_numeric(df['CHANGEseq_reads'], errors='coerce')

# Plotting functions
def plot_changeseq_reads_split(df, label, base_filename):
    # Split data into two groups
    reads_below_100 = df[df['CHANGEseq_reads'] <= 100]['CHANGEseq_reads']
    reads_above_100 = df[df['CHANGEseq_reads'] > 100]['CHANGEseq_reads']
    
    # Plot for reads 0-100
    plt.figure(figsize=(10, 6))
    ax = sns.histplot(reads_below_100, kde=True, bins=30)
    
    # Add value labels on top of each bar
    for i in ax.patches:
        ax.text(i.get_x() + i.get_width()/2., i.get_height(),
                int(i.get_height()),
                ha='center', va='bottom')
    
    plt.title(f'Distribution of CHANGEseq_reads ({label}) - 0 to 100 reads')
    plt.xlabel('CHANGEseq_reads')
    plt.ylabel('Frequency')
    plt.xlim(0, 100)
    plt.grid(True)
    plt.savefig(os.path.join(qc_dir, f'{base_filename}_0_100.png'))
    plt.close()
    
    # Plot for reads above 100
    if len(reads_above_100) > 0:  # Only create plot if there are values above 100
        plt.figure(figsize=(10, 6))
        ax = sns.histplot(reads_above_100, kde=True, bins=30)
        
        # Add value labels on top of each bar
        for i in ax.patches:
            ax.text(i.get_x() + i.get_width()/2., i.get_height(),
                    int(i.get_height()),
                    ha='center', va='bottom')
        
        plt.title(f'Distribution of CHANGEseq_reads ({label}) - Above 100 reads')
        plt.xlabel('CHANGEseq_reads')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.savefig(os.path.join(qc_dir, f'{base_filename}_above_100.png'))
        plt.close()

def plot_changeseq_offtarget_sequence(df, label, filename):
    off_target_sequences = df['offtarget_sequence'].dropna().astype(str)
    all_chars = ''.join(off_target_sequences)
    char_counts = pd.Series(list(all_chars)).value_counts()

    plt.figure(figsize=(10, 6))
    ax = char_counts.plot(kind='bar')
    
    # Add value labels on top of each bar
    for i in range(len(char_counts)):
        plt.text(i, char_counts[i], str(char_counts[i]),
                ha='center', va='bottom')
    
    plt.title(f'Character Distribution in off_target_sequence ({label})')
    plt.xlabel('Character')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(os.path.join(qc_dir, filename))
    plt.close()

def plot_changeseq_offtarget_length(df, label, filename):
    df['offtarget_length'] = df['offtarget_sequence'].dropna().astype(str).apply(len)
    plt.figure(figsize=(10, 6))
    ax = sns.histplot(df['offtarget_length'], kde=True, bins=30)
    
    # Add value labels on top of each bar
    for i in ax.patches:
        ax.text(i.get_x() + i.get_width()/2., i.get_height(),
                int(i.get_height()),
                ha='center', va='bottom')
    
    plt.title(f'Distribution of off_target_sequence Length ({label})')
    plt.xlabel('Offtarget Sequence Length')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(os.path.join(qc_dir, filename))
    plt.close()

def plot_cas_offinder_offtarget_sequence(df, label, filename):
    off_target_sequences = df['offtarget_sequence'].dropna().astype(str)
    all_chars = ''.join(off_target_sequences)
    char_counts = pd.Series(list(all_chars)).value_counts()

    plt.figure(figsize=(10, 6))
    ax = char_counts.plot(kind='bar')
    
    # Add value labels on top of each bar
    for i in range(len(char_counts)):
        plt.text(i, char_counts[i], str(char_counts[i]),
                ha='center', va='bottom')
    
    plt.title(f'Character Distribution in off_target_sequence ({label})')
    plt.xlabel('Character')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(os.path.join(qc_dir, filename))
    plt.close()

def plot_num_samples_combined(dfs, labels, filename):
    num_samples = [len(df) for df in dfs]
    plt.figure(figsize=(8, 6))
    ax = plt.bar(labels, num_samples, color=['skyblue', 'lightgreen', 'salmon', 'lightcoral'])
    
    # Add value labels on top of each bar
    for i, v in enumerate(num_samples):
        plt.text(i, v, str(v),
                ha='center', va='bottom')
    
    plt.title('Number of Samples in Each File')
    plt.ylabel('Number of Samples')
    plt.grid(True)
    plt.savefig(os.path.join(qc_dir, filename))
    plt.close()

# Generate the plots
plot_changeseq_reads_split(non_filtered_changeseq_df, 'Non-filtered', 'non_filtered_changeseq_reads')
plot_changeseq_reads_split(filtered_changeseq_df, 'Filtered', 'filtered_changeseq_reads')

plot_changeseq_offtarget_sequence(non_filtered_changeseq_df, 'Non-filtered', 'non_filtered_changeseq_offtarget_sequence_chars.png')
plot_changeseq_offtarget_length(non_filtered_changeseq_df, 'Non-filtered', 'non_filtered_changeseq_offtarget_length.png')

plot_changeseq_offtarget_sequence(filtered_changeseq_df, 'Filtered', 'filtered_changeseq_offtarget_sequence_chars.png')
plot_changeseq_offtarget_length(filtered_changeseq_df, 'Filtered', 'filtered_changeseq_offtarget_length.png')

plot_cas_offinder_offtarget_sequence(non_filtered_cas_offinder_df, 'Non-filtered', 'non_filtered_cas_offinder_offtarget_sequence_chars.png')
plot_cas_offinder_offtarget_sequence(filtered_cas_offinder_df, 'Filtered', 'filtered_cas_offinder_offtarget_sequence_chars.png')

dfs = [non_filtered_changeseq_df, filtered_changeseq_df, non_filtered_cas_offinder_df, filtered_cas_offinder_df]
labels = ['Non-filtered CHANGEseq', 'Filtered CHANGEseq', 'Non-filtered Cas-OFFinder', 'Filtered Cas-OFFinder']
plot_num_samples_combined(dfs, labels, 'num_samples_combined.png')
os.remove(os.path.join(qc_dir, 'cas_offinder_output_4.txt'))  # Adjust the file name if necessary

print("Plots generated and saved in the 'QC' directory.")