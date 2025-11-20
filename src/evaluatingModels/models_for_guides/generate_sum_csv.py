import os
import pandas as pd

target_sample_map = {
        "GTCACCAATCCTGTCCCTAGNGG": "AAVS1_site_1",
    "GGGAACCCAGCGAGTGAAGANGG": "AAVS1_site_10",
    "GGTGAGGGAGGAGAGATGCCNGG": "AAVS1_site_11",
    "GCGCCGAGAAGGAAGTGCTCNGG": "AAVS1_site_12",
    "GTCCCCTCCACCCCACAGTGNGG": "AAVS1_site_13",
    "GGGGCCACTAGGGACAGGATNGG": "AAVS1_site_14",
    "GTCCCTAGTGGCCCCACTGTNGG": "AAVS1_site_2",
    "GAGCCACATTAACCGGCCCTNGG": "AAVS1_site_3",
    "GCTCGGGGACACAGGATCCCNGG": "AAVS1_site_4",
    "GGAAGGAGGAGGCCTAAGGANGG": "AAVS1_site_5",
    "GCAAACATGCTGTCCTGAAGNGG": "AAVS1_site_6",
    "GGCCCCACTGTGGGGTGGAGNGG": "AAVS1_site_7",
    "GCTGTCCTGAAGTGGACATANGG": "AAVS1_site_8",
    "GGAATCTGCCTAACAGGAGGNGG": "AAVS1_site_9",
    "GGCCGAGATGTCTCGCTCCGNGG": "B2M_site_1",
    "GCTACTCTCTCTTTCTGGCCNGG": "B2M_site_2",
    "GAGTAGCGCGAGCACAGCTANGG": "B2M_site_3",
    "GGCCACGGAGCGAGACATCTNGG": "B2M_site_4",
    "GAAGTTGACTTACTGAAGAANGG": "B2M_site_5",
    "GCATACTCATCTTTTTCAGTNGG": "B2M_site_6",
    "GGCATACTCATCTTTTTCAGNGG": "B2M_site_7",
    "GGCAGAAACCCTGGTGGTCGNGG": "CBLB_site_4",
    "GATTTCCTCCTCGACCACCANGG": "CBLB_site_5",
    "GGATTTCCTCCTCGACCACCNGG": "CBLB_site_6",
    "GGGTATTATTGATGCTATTCNGG": "CBLB_site_8",
    "GATGCTATTCAGGATGCAGTNGG": "CBLB_site_9",
    "GGCAGCATAGTGAGCCCAGANGG": "CCR5_site_11",
    "GACATTAAAGATAGTCATCTNGG": "CCR5_site_13",
    "GGTGACAAGTGTGATCACTTNGG": "CCR5_site_14",
    "GCTGTGTTTGCGTCTCTCCCNGG": "CCR5_site_15",
    "GTATGGAAAATGAGAGCTGCNGG": "CCR5_site_16",
    "GTGAGTAGAGCGGAGGCAGGNGG": "CCR5_site_3",
    "GTAGAGCGGAGGCAGGAGGCNGG": "CCR5_site_4",
    "GCTGCCGCCCAGTGGGACTTNGG": "CCR5_site_5",
    "GCAGCATAGTGAGCCCAGAANGG": "CCR5_site_7",
    "GGACAGTAAGAAGGAAAAACNGG": "CCR5_site_8",
    "GGTACCTATCGATTGTCAGGNGG": "CCR5_site_9",
    "GCACGTGGCCCAGCCTGCTGNGG": "CTLA4_site_1",
    "GAGGTTCACTTGATTTCCACNGG": "CTLA4_site_10",
    "GGCCAGTACCACAGCAGGCTNGG": "CTLA4_site_11",
    "GCACAAGGCTCAGCTGAACCNGG": "CTLA4_site_12",
    "GGGACTCTACATCTGCAAGGNGG": "CTLA4_site_13",
    "GGCCCAGCCTGCTGTGGTACNGG": "CTLA4_site_2",
    "GTGGTACTGGCCAGCAGCCGNGG": "CTLA4_site_3",
    "GTGTGTGAGTATGCATCTCCNGG": "CTLA4_site_4",
    "GCTTCGGCAGGCTGACAGCCNGG": "CTLA4_site_5",
    "GTGCGGCAACCTACATGATGNGG": "CTLA4_site_6",
    "GCTGGCGATGCCTCGGCTGCNGG": "CTLA4_site_7",
    "GCAGATGGAATCATCTAGGANGG": "CTLA4_site_8",
    "GGACTGAGGGCCATGGACACNGG": "CTLA4_site_9",
    "GATAACTACACCGAGGAAATNGG": "CXCR4_site_1",
    "GCCGTGGCAAACTGGTACTTNGG": "CXCR4_site_10",
    "GTACAGGCTGCACCTGTCAGNGG": "CXCR4_site_11",
    "GCATTTTCTTCACGGAAACANGG": "CXCR4_site_2",
    "GAAGATGATGGAGTAGATGGNGG": "CXCR4_site_3",
    "GGGCAATGGATTGGTCATCCNGG": "CXCR4_site_4",
    "GAAGCATGACGGACAAGTACNGG": "CXCR4_site_5",
    "GAAGCGTGATGACAAAGAGGNGG": "CXCR4_site_6",
    "GAAGAAACTGAGAAGCATGANGG": "CXCR4_site_7",
    "GTCCCCTGAGCCCATTTCCTNGG": "CXCR4_site_8",
    "GAGGGCTCACCAGAGGTAGGNGG": "FAS_site_1",
    "GCTGACCCCGCTGGGCAGGCNGG": "FAS_site_2",
    "GGGGCAGCTCCGGCGCTCCTNGG": "FAS_site_3",
    "GTGGAGCGCAGTGGTCTCCGNGG": "FAS_site_4",
    "GCTGCCCCGCCTGCCCAGCGNGG": "FAS_site_5",
    "GATGTGGGAGGCTCAGTTCCNGG": "LAG3_site_1",
    "GGGCTGCAGGGGAGCTGGGCNGG": "LAG3_site_10",
    "GCTGTTTCTGCAGCCGCTTTNGG": "LAG3_site_2",
    "GCTGCAGAAACAGCAAGCCCNGG": "LAG3_site_3",
    "GCCTCTCCAGCCAGGGGCTGNGG": "LAG3_site_4",
    "GGTCCCGGTGGTGTGGGCCCNGG": "LAG3_site_5",
    "GGTGGTGTGGGCCCAGGAGGNGG": "LAG3_site_6",
    "GCTGGGCAGGAGCCCCCTCCNGG": "LAG3_site_7",
    "GGGGGATTGTGGGGCTGCAGNGG": "LAG3_site_8",
    "GAAGGCTGAGATCCTGGAGGNGG": "LAG3_site_9",
    "GGCGCCCTGGCCAGTCGTCTNGG": "PDCD1_site_1",
    "GGAGAAGGTGGGGGGGTTCCNGG": "PDCD1_site_10",
    "GAAGGTGGCGTTGTCCCCTTNGG": "PDCD1_site_11",
    "GAGAAGGTGGGGGGGTTCCANGG": "PDCD1_site_12",
    "GCGTGACTTCCACATGAGCGNGG": "PDCD1_site_13",
    "GGACCGCAGCCAGCCCGGCCNGG": "PDCD1_site_14",
    "GTTGGAGAAGCTGCAGGTGANGG": "PDCD1_site_15",
    "GCTTGTCCGTCTGGTTGCTGNGG": "PDCD1_site_16",
    "GCCCTGGCCAGTCGTCTGGGNGG": "PDCD1_site_2",
    "GTCTGGGCGGTGCTACAACTNGG": "PDCD1_site_3",
    "GGGCGGTGCTACAACTGGGCNGG": "PDCD1_site_4",
    "GCCCTGCTCGTGGTGACCGANGG": "PDCD1_site_5",
    "GGTCACCACGAGCAGGGCTGNGG": "PDCD1_site_6",
    "GGGGGGTTCCAGGGCCTGTCNGG": "PDCD1_site_7",
    "GAGCAGGGCTGGGGAGAAGGNGG": "PDCD1_site_8",
    "GGGGGTTCCAGGGCCTGTCTNGG": "PDCD1_site_9",
    "GGAAACTTGGCCACTCTATGNGG": "PTPN2_site_1",
    "GGCACCAACTGGATGGATCANGG": "PTPN2_site_2",
    "GTCTCCCTGATCCATCCAGTNGG": "PTPN2_site_3",
    "GGTGGATGATGGTGCCGTCGNGG": "PTPN6_site_1",
    "GGGATCAGGTGACCCATATTNGG": "PTPN6_site_2",
    "GATTTCTATGACCTGTATGGNGG": "PTPN6_site_3",
    "GGTTTCACCGAGACCTCAGTNGG": "PTPN6_site_4",
    "GAGACCCTGCTCAAGGGCCGNGG": "PTPN6_site_5",
    "GATGCAGAGACCCTGCTCAANGG": "PTPN6_site_6",
    "GGGGATTTCTATGACCTGTANGG": "PTPN6_site_7",
    "GTTTGCGACTCTGACAGAGCNGG": "PTPN6_site_8",
    "GTGGGATCGGAGCAGTTCAGNGG": "PTPN6_site_9",
    "GTCAGGGTTCTGGATATCTGNGG": "TRAC_site_1",
    "GCTGGTACACGGCAGGGTCANGG": "TRAC_site_2",
    "GAGAATCAAAATCGGTGAATNGG": "TRAC_site_3",
    "GACACCTTCTTCCCCAGCCCNGG": "TRAC_site_4",
    "GTCGAGAAAAGCTTTGAAACNGG": "TRAC_site_5",
    "GAACAAGGTGTTCCCACCCGNGG": "TRBC1_site_1",
    "GGTGCACAGTGGGGTCAGCANGG": "TRBC1_site_2"
}


# הנתיב הבסיסי
base_dir = r'\src\evaluatingModels\models_for_guides'

# תתי-תיקיות
subdirs = [
    'inference_1_no_features',
    'inference_1_with_features',
    'inference_2_no_features',
    'inference_2_with_features'
]

rows = []

for subdir in subdirs:
    folder_path = os.path.join(base_dir, subdir)
    
    # חילוץ group number
    group_number = int(subdir.split('_')[1])
    
    # ISfeatures כטקסט
    is_features = 'features' if 'with_features' in subdir else 'no-features'

    for filename in os.listdir(folder_path):
        if filename.endswith('.csv'):
            guide = filename.split('_')[0]
            file_path = os.path.join(folder_path, filename)

            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            for i, line in enumerate(lines):
                if line.startswith("Model:"):
                    model_name = line.split("Model:")[1].strip()
                    
                    # Isbalanced כטקסט
                    is_balanced = 'balanced' if 'balanced' in model_name else 'unbalanced'
                    
                    try:
                        auroc = float(lines[i + 2].split("AUROC:")[1].strip())
                        auprc = float(lines[i + 3].split("AUPRC:")[1].strip())
                    except (IndexError, ValueError):
                        continue  # דלג אם יש שגיאה

                    rows.append({
                        "Group_number": group_number,
                        "ISfeatures": is_features,
                        "Isbalanced": is_balanced,
                        "guide": target_sample_map[guide],
                        "AUROC": auroc,
                        "AUPRC": auprc
                    })

# יצירת טבלה
df = pd.DataFrame(rows)

# שמירה לאקסל
output_path = os.path.join(base_dir, 'summary_by_guide1.xlsx')
df.to_excel(output_path, index=False)

print(f"file created: {output_path}")
