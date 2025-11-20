def load_guides_from_file(path):
    with open(path, 'r') as file:
        content = file.read().strip()
        guides = [guide.strip() for guide in content.split(',') if guide.strip()]
    return set(guides)

def find_overlap(file1, file2):
    guides1 = load_guides_from_file(file1)
    guides2 = load_guides_from_file(file2)

    overlap = guides1.intersection(guides2)
    print(f"\n✅ Found {len(overlap)} overlapping guide(s):")
    for guide in sorted(overlap):
        print(guide)

    return overlap

# Example usage:
file1 = 'Test_guides_1.txt'  # Replace with your actual path
file2 = 'Test_guides_2.txt'  # Replace with your actual path

if __name__ == "__main__":
    find_overlap(file1, file2)
