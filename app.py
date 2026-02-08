from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load the model
try:
    with open('student_model.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    print("Error: Model file not found. Please run model.py first.")
    exit()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get data
            attendance = float(request.form['attendance'])
            hours_studied = float(request.form['hours_studied'])
            previous_scores = float(request.form['previous_scores'])
            tutoring_sessions = float(request.form['tutoring_sessions'])
            physical_activity = float(request.form['physical_activity'])
            sleep_hours = float(request.form['sleep_hours'])
            access_to_resources = request.form['access_to_resources']
            parental_involvement = request.form['parental_involvement']

            # DataFrame
            input_data = pd.DataFrame(
                [[attendance, hours_studied, previous_scores, tutoring_sessions, 
                  physical_activity, sleep_hours, access_to_resources, parental_involvement]],
                columns=['Attendance', 'Hours_Studied', 'Previous_Scores', 'Tutoring_Sessions', 
                         'Physical_Activity', 'Sleep_Hours', 'Access_to_Resources', 'Parental_Involvement']
            )

            # Predict
            prediction = model.predict(input_data)[0]
            final_score = round(max(0, min(100, prediction)), 1)
            
            # Pass the prediction AND the class average (67.2) to the HTML
            return render_template('index.html', 
                                   prediction_text=f'{final_score}',
                                   prediction_score=final_score,
                                   class_average=67.2)
        
        except Exception as e:
            return render_template('index.html', 
                                   prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    # host='0.0.0.0' makes the server accessible to other devices on the same WiFi
    app.run(host='0.0.0.0', port=5000, debug=True)