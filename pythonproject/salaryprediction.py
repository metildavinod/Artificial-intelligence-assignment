import pandas as pd

# Load the dataset
df = pd.read_csv('Salary Data.csv')

# Display the first few rows
print(df.head())

# Check for missing values
print(df.isnull().sum())

# Check data types
print(df.dtypes)

# Basic statistics
print(df.describe(include='all'))


# Drop rows with any missing values
df = df.dropna()


import seaborn as sns
import matplotlib.pyplot as plt

# Salary distribution
sns.histplot(df['Salary'], kde=True)
plt.title('Salary Distribution')
plt.xlabel('Salary')
plt.show()

# Salary by Education Level
sns.boxplot(x='Education Level', y='Salary', data=df)
plt.title('Salary by Education Level')
plt.show()

# Salary by Years of Experience
sns.scatterplot(x='Years of Experience', y='Salary', hue='Education Level', data=df)
plt.title('Salary vs. Years of Experience')
plt.show()


from sklearn.preprocessing import LabelEncoder

# Encode categorical variables
le_edu = LabelEncoder()
df['Education Level'] = le_edu.fit_transform(df['Education Level'])

le_job = LabelEncoder()
df['Job Title'] = le_job.fit_transform(df['Job Title'])

le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])



# Features and target
X = df[['Education Level', 'Years of Experience', 'Job Title', 'Gender', 'Age']]
y = df['Salary']
print(df.head())        # Shows the DataFrame with encoded columns
print(X.head())         # Shows the features
print(y.head())         # Shows the target (Salary)



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Linear Regression Results:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))



from sklearn.ensemble import RandomForestRegressor

# Train Random Forest model
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# Evaluate Random Forest model
print("Random Forest Results:")
print("Mean Squared Error:", mean_squared_error(y_test, rf_pred))
print("R^2 Score:", r2_score(y_test, rf_pred))




# --- Predict Salary ---

# Ask user for input values
print("\n=== Predict Salary ===")
edu_input = input("Enter Education Level: ")
exp_input = float(input("Enter Years of Experience: "))
job_input = input("Enter Job Title: ")
gender_input = input("Enter Gender (Male/Female): ")
age_input = int(input("Enter Age: "))

# Create DataFrame from user input
input_data = pd.DataFrame({
    'Education Level': [edu_input],
    'Years of Experience': [exp_input],
    'Job Title': [job_input],
    'Gender': [gender_input],
    'Age': [age_input]
})

# Encode categorical features using same encoders
try:
    input_data['Education Level'] = le_edu.transform(input_data['Education Level'])
    input_data['Job Title'] = le_job.transform(input_data['Job Title'])
    input_data['Gender'] = le_gender.transform(input_data['Gender'])
except ValueError as e:
    print("\n⚠️ Error: One or more inputs do not match the trained categories.")
    print("Please enter values that exist in the dataset.")
    print("Error details:", e)
else:
    # Predict salary
    predicted_salary = rf_model.predict(input_data)
    print(f"\n💰 Predicted Salary: ${predicted_salary[0]:,.2f}")



import numpy as np

feature_names = X.columns
importances = rf_model.feature_importances_

plt.figure(figsize=(8, 4))
sns.barplot(x=importances, y=feature_names)
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()


