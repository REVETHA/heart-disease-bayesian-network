from utils.preprocessing import load_and_clean_data

data = load_and_clean_data("data/heart.csv")

print("Dataset shape:", data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nTarget distribution:")
print(data["num"].value_counts())