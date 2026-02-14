import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score

# Load data
df = pd.read_csv("data.csv")

# Convert categorical to numeric
df["region"] = df["region"].map({"Urban": 2, "SemiUrban": 1, "Rural": 0})
df["marketing_exposure"] = df["marketing_exposure"].map({"Low": 0, "Medium": 1, "High": 2})

X = df[["visits", "last_month_prescriptions", "region", "marketing_exposure"]]
y = df["prescribed"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
