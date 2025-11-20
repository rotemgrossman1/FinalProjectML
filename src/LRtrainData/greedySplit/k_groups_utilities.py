import pandas as pd
import numpy as np
import os

def create_k_balanced_groups(dataset, target_column, label_column, k, output_name, separate_grna_path, y_labels_tup=None, constrained_guides=None):
    if y_labels_tup is None:
        dataset = pd.read_csv(dataset)
        guides = list(set(dataset[target_column]))
        y_labels = [dataset[dataset[target_column] == guide][label_column].values for guide in guides]
    else:
        guides, y_labels = y_labels_tup
    
    sum_labels = [np.sum(array > 0) for array in y_labels]
    sorted_indices = np.argsort(sum_labels)[::-1]
    
    keep_constrained_separate = constrained_guides[1] if constrained_guides else False
    constrained_indices = [guides.index(g) for g in constrained_guides[0]] if constrained_guides else []
    sorted_indices = [i for i in sorted_indices if i not in constrained_indices]
    
    k_groups = fill_k_groups_indices(k, sum_labels, sorted_indices, constrained_indices, keep_constrained_separate)
    write_guides_separately(k_groups, guides, separate_grna_path)
    save_partition_info(k_groups, y_labels, guides, output_name)

def fill_k_groups_indices(k, sum_labels, sorted_indices, constrained_indices=None, keep_separate=False):
    if k > len(sorted_indices):
        raise ValueError("K is larger than the number of guides")
    
    groups = [[sorted_indices[i]] for i in range(k - 1)] if constrained_indices else [[sorted_indices[i]] for i in range(k)]
    if constrained_indices and not keep_separate:
        groups.append(constrained_indices)
    
    for index in sorted_indices[k:]:
        min_sum_group = min(groups, key=lambda g: sum(sum_labels[i] for i in g), default=groups[0])
        min_sum_group.append(index)
    
    if keep_separate:
        groups.append(constrained_indices)
    
    return groups

def write_guides_separately(k_groups, guides, output_path):
    os.makedirs(output_path, exist_ok=True)
    
    for i, group in enumerate(k_groups):
        train_file = os.path.join(output_path, f"Train_guides_{i+1}.txt")
        test_file = os.path.join(output_path, f"Test_guides_{i+1}.txt")
        
        all_indices = set(range(len(guides)))
        test_indices = set(group)
        train_indices = list(all_indices - test_indices)
        
        with open(test_file, "w") as f:
            f.write(", ".join(guides[idx] for idx in test_indices))
        
        with open(train_file, "w") as f:
            f.write(", ".join(guides[idx] for idx in train_indices))

def save_partition_info(k_groups, labels, guides, output_name):
    complete_info = [{
        "Partition": i + 1,
        "Positives": sum(np.sum(labels[idx] > 0) for idx in group),
        "Negatives": sum(np.sum(labels[idx] <= 0) for idx in group),
        "Guides_amount": len(group),
        "Guides": [guides[idx] for idx in group]
    } for i, group in enumerate(k_groups)]
    
    pd.DataFrame(complete_info).to_csv(f"{output_name}.csv", index=False)
    print(f"Partition information saved at {output_name}.csv")
