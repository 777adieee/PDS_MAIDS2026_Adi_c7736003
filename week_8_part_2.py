import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Task 1
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Exam_Score": [40, 42, 50, 55, 60, 65, 70, 75, 85, 90],
}
df = pd.DataFrame(data)
print(df)

# Task 2
plt.figure()
plt.scatter(df["Hours_Studied"], df["Exam_Score"])
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.show()

# Task 3
X = df[["Hours_Studied"]]
y = df["Exam_Score"]

# Task 4
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Task 5
model = LinearRegression()
model.fit(X_train, y_train)

# Task 6
predictions = model.predict(X_test)
print(predictions)

# Task 7
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print("Mean Squared Error:", mse)
print("R^2 Score:", r2)

# Task 8
plt.figure()
plt.scatter(X, y)
plt.plot(X, model.predict(X), color="red")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.show()

# Task 9
print(model.predict([[7.5]]))

# Challenge 1
multi_df = pd.DataFrame({
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [60, 65, 70, 72, 75, 80, 85, 88, 92, 95],
    "Exam_Score": [40, 44, 50, 56, 61, 67, 73, 79, 86, 92],
})
Xm_train, Xm_test, ym_train, ym_test = train_test_split(
    multi_df[["Hours_Studied", "Attendance"]],
    multi_df["Exam_Score"],
    test_size=0.2,
    random_state=42,
)
multi_model = LinearRegression()
multi_model.fit(Xm_train, ym_train)
print("Challenge 1 R^2:", r2_score(ym_test, multi_model.predict(Xm_test)))

# Challenge 2
bad_df = pd.DataFrame({
    "X": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "y": [10, 40, 90, 60, 20, 15, 55, 95, 30, 5],
})
Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    bad_df[["X"]], bad_df["y"], test_size=0.2, random_state=42
)
bad_model = LinearRegression()
bad_model.fit(Xb_train, yb_train)
print("Challenge 2 R^2:", r2_score(yb_test, bad_model.predict(Xb_test)))
