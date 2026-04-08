from django.shortcuts import render
import joblib
import numpy as np
import os

# Load the model
model_path = os.path.join(os.path.dirname(__file__), 'heart_model.joblib')
model = joblib.load(model_path)

def home(request):
    return render(request, 'home.html')

def predict(request):
    if request.method == 'POST':
        try:
            # Extract 15 inputs in the same order as the model expects
            features = [
                float(request.POST['Age']),
                float(request.POST['RestingBP']),
                float(request.POST['Cholesterol']),
                float(request.POST['FastingBS']),
                float(request.POST['MaxHR']),
                float(request.POST['Oldpeak']),
                float(request.POST['Sex_M']),
                float(request.POST['ChestPainType_ATA']),
                float(request.POST['ChestPainType_NAP']),
                float(request.POST['ChestPainType_TA']),
                float(request.POST['RestingECG_Normal']),
                float(request.POST['RestingECG_ST']),
                float(request.POST['ExerciseAngina_Y']),
                float(request.POST['ST_Slope_Flat']),
                float(request.POST['ST_Slope_Up'])
            ]

            # Convert to numpy array and predict
            final_features = np.array(features).reshape(1, -1)
            prediction = model.predict(final_features)[0]

            result = "Heart Disease Detected 💔" if prediction == 1 else "No Heart Disease ❤️"
            return render(request, 'result.html', {'result': result})

        except Exception as e:
            return render(request, 'result.html', {'result': f'Error: {e}'})
    else:
        return render(request, 'home.html')
