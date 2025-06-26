# Disease Prediction System Web Application

This is a web-based disease prediction system that uses machine learning to predict diseases based on symptoms.

## Features

- Interactive symptom selection interface
- Real-time symptom search
- Disease prediction with confidence score
- Modern and responsive UI

## Setup Instructions

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage

1. Select symptoms from the list or use the search box to find specific symptoms
2. Click on symptoms to add/remove them from your selection
3. Click "Predict Disease" to get the prediction
4. View the predicted disease and confidence score

## Files Structure

- `app.py` - Main Flask application
- `templates/index.html` - Web interface
- `Training.csv` - Training dataset
- `requirements.txt` - Python dependencies
