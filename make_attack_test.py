
import pandas as pd
import json

file_path = (
    "ml/data/processed/"
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_features.csv"
)

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

attack = df[df["Target"] == 1].iloc[0]

features = attack.drop(
    labels=["Target", "Label"],
    errors="ignore"
)

features = features.fillna(0)

test_data = {
    "features": features.to_dict()
}

with open("attack_test.json", "w") as file:
    json.dump(test_data, file, indent=4)

print("ATTACK test JSON created successfully!")
print("Number of features:", len(features))
print("Target:", attack["Target"])
print("File: attack_test.json")
