import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import pickle

# 1. Load your dataset
# Make sure StudentPerformanceFactors.csv is in the same folder!
try:
    df = pd.read_csv('StudentPerformanceFactors.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'StudentPerformanceFactors.csv' not found. Please check the file name.")
    exit()

# Drop missing values
df = df.dropna()

# 2. Select the top features
features = [
    'Attendance', 'Hours_Studied', 'Previous_Scores', 'Tutoring_Sessions', 
    'Physical_Activity', 'Sleep_Hours', 'Access_to_Resources', 'Parental_Involvement'
]

X = df[features]
y = df['Exam_Score'] 

# 3. Define column types
categorical_cols = ['Access_to_Resources', 'Parental_Involvement']
numerical_cols = ['Attendance', 'Hours_Studied', 'Previous_Scores', 
                  'Tutoring_Sessions', 'Physical_Activity', 'Sleep_Hours']

ordinal_categories = [['Low', 'Medium', 'High'], ['Low', 'Medium', 'High']]

# 4. Build Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OrdinalEncoder(categories=ordinal_categories), categorical_cols)
    ]
)

# 5. Build and Train Pipeline
print("Training Model...")
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Output Accuracy
score = pipeline.score(X_test, y_test)
print(f"Model R2 Score: {round(score * 100, 2)}%")

# 6. Save the model
with open('student_model.pkl', 'wb') as file:
    pickle.dump(pipeline, file)

print("Success! Model saved as 'student_model.pkl'")