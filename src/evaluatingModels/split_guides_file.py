import os
import re

def sanitize_filename(name):
    """Sanitize string to be safe for filenames."""
    return re.sub(r'[<>:"/\\|?*\s]', '_', name.strip())[:100]  # Limit to 100 chars for safety

def split_guides(input_file, output_dir):
    with open(input_file, 'r') as f:
        for line in f:
            # Split on comma if there are multiple guides per line
            guides = [g.strip() for g in line.strip().split(',') if g.strip()]
            for guide in guides:
                filename = sanitize_filename(guide) + ".txt"
                filepath = os.path.join(output_dir, filename)
                try:
                    with open(filepath, 'w') as out_file:
                        out_file.write(guide + '\n')
                except OSError as e:
                    print(f"⚠️ Skipped invalid guide: {guide} -> {e}")

# Paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'randomSplitNoOverlap'))
guides_1_path = os.path.join(base_dir, 'Test_guides_1.txt')
guides_2_path = os.path.join(base_dir, 'Test_guides_2.txt')

output_dir_1 = os.path.join(os.path.dirname(__file__), 'guides_1')
output_dir_2 = os.path.join(os.path.dirname(__file__), 'guides_2')

os.makedirs(output_dir_1, exist_ok=True)
os.makedirs(output_dir_2, exist_ok=True)

split_guides(guides_1_path, output_dir_1)
split_guides(guides_2_path, output_dir_2)

print("✅ Splitting complete.")
