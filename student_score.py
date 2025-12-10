# --------------------------------------
# STUDENT SCORE PREDICTION (LINEAR REGRESSION)
# --------------------------------------

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Create Dataset
# You can change or add more values!
study_hours = [1, 2, 3, 4, 5, 6, 7, 8, 9]
student_scores = [35, 40, 50, 55, 60, 65, 70, 78, 85]

data = pd.DataFrame({
    "Hours": study_hours,
    "Scores": student_scores
})

print("Dataset:")
print(data)

# Step 2: Visualize the Data
plt.scatter(data["Hours"], data["Scores"])
plt.xlabel("Study Hours")
plt.ylabel("Marks Scored")
plt.title("Study Hours vs Student Score")
plt.show()

# Step 3: Split data (Train 80% / Test 20%)
X = data[["Hours"]]   # input feature
y = data["Scores"]     # output label

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict on test data
y_pred = model.predict(X_test)

print("\nPredicted Scores:", y_pred)
print("Actual Scores:", list(y_test))

# Step 6: Evaluate Model
print("\nMean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Step 7: Predict marks for a new student
hours = float(input("\nEnter study hours to predict the score: "))
predicted_score = model.predict([[hours]])
print(f"Predicted Score for {hours} hours of study = {predicted_score[0]:.2f}")
