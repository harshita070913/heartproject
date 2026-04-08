❤️ Heart Disease Prediction System

A full-stack machine learning web application that predicts the likelihood of heart disease based on patient clinical inputs.

🚀 Features
🩺 Input patient health data (age, BP, cholesterol, etc.)
🤖 Predict likelihood of heart disease using a trained ML model
📊 Displays prediction results instantly
🌐 Built with Django for full-stack web functionality
⚡ Also includes a Streamlit version for quick interaction
🧠 How It Works
User enters clinical details through a web form
Data is processed and converted into a feature vector
The trained machine learning model predicts the outcome
Result is displayed as Heart Disease Detected / Not Detected
🛠️ Tech Stack
Backend: Python, Django
Frontend: HTML, CSS
Machine Learning: Scikit-learn
Data Processing: Pandas, NumPy
Model Storage: Joblib
EDA & Training: Jupyter Notebook
📁 Project Structure
heart-project/
│── app/
│── templates/
│── static/
│── eda/
│── manage.py
│── heart_model.joblib
▶️ How to Run
Clone the repository
Install dependencies:
pip install django pandas numpy scikit-learn joblib
Run migrations:
python manage.py migrate
Start server:
python manage.py runserver
Open in browser:
http://127.0.0.1:8000/
📊 Future Improvements
Improve UI with dropdown inputs instead of manual encoding
Add model accuracy and evaluation metrics
Deploy the application online
Enhance prediction using advanced models
🙌 Author

Harshita A
https://github.com/harshita070913
