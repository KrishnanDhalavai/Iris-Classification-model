import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. LOAD DATA
data = pd.read_csv("iris.csv")   # make sure file name matches exactly

print("First 5 rows of data:")
print(data.head())
print("\nColumns:", data.columns)

# 2. IF SPECIES IS TEXT, CONVERT TO NUMBERS
# Adjust the column name "species" if your CSV uses a slightly different name
species_map = {
    "Iris-setosa": 0,
    "Iris-Setosa": 0,
    "Iris-versicolor": 1,
    "Iris-Vercicolor": 1,   # in case of spelling like you typed
    "Iris-virginica": 2,
    "Iris-wVirginica": 2,
}
data["species"] = data["species"].map(species_map)

print("\nUnique encoded species values:", data["species"].unique())

# 3. FEATURES (X) AND TARGET (y)
X = data[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = data["species"]

# 4. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# 5. TRAIN MODEL
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 6. PREDICT ON TEST SET
y_pred = model.predict(X_test)

# 7. EVALUATE
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n=== MODEL PERFORMANCE ON TEST SET ===")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. TEST WITH YOUR OWN MANUAL INPUT
# Example flower:
# sepal_length = 5.1, sepal_width = 3.5, petal_length = 1.4, petal_width = 0.2

new_sample = [[5.1, 3.5, 1.4, 0.2]]   # change these values to test other flowers
pred_label = model.predict(new_sample)[0]

reverse_map = {0: "setosa", 1: "versicolor", 2: "virginica"}

# === USER INPUT PREDICTION ===

print("\n\n=== Predict Species from User Input ===")

# Take inputs from the user
sl = float(input("Enter Sepal Length: "))
sw = float(input("Enter Sepal Width: "))
pl = float(input("Enter Petal Length: "))
pw = float(input("Enter Petal Width: "))

# Arrange input for model
user_input = [[sl, sw, pl, pw]]

# Predict
pred_label = model.predict(user_input)[0]

reverse_map = {0: "setosa", 1: "versicolor", 2: "virginica"}

print("\nPredicted Species:", reverse_map[pred_label])
