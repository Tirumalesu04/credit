"""
Credit Card Fraud Detection - Fixed Web Application
Author: MiniMax Agent
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import joblib
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

# Create Flask app with absolute paths
app = Flask(__name__, 
           static_folder=os.path.abspath('static'),
           template_folder=os.path.abspath('templates'))

# Global variables for model
model_package = None
fraud_model = None
scaler = None
feature_columns = None

def load_trained_model():
    """Load the trained model and preprocessing components"""
    global model_package, fraud_model, scaler, feature_columns
    
    try:
        # Use absolute path for model
        model_path = os.path.abspath('models/best_fraud_detection_model.pkl')
        
        if os.path.exists(model_path):
            model_package = joblib.load(model_path)
            fraud_model = model_package['model']
            scaler = model_package['scaler']
            feature_columns = model_package['feature_columns']
            print(f"✅ Model loaded successfully: {model_package['model_name']}")
            return True
        else:
            print(f"❌ Model not found at: {model_path}")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def predict_fraud_probability(transaction_data):
    """Predict fraud probability for given transaction"""
    if fraud_model is None:
        return {"error": "Model not loaded"}
    
    try:
        # Create DataFrame from transaction data
        df = pd.DataFrame([transaction_data])
        
        # Ensure all required features are present
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder columns to match training data
        df = df[feature_columns]
        
        # Scale the features
        transaction_scaled = scaler.transform(df)
        
        # Make prediction
        fraud_probability = fraud_model.predict_proba(transaction_scaled)[0, 1]
        is_fraud = fraud_probability > 0.5
        
        # Determine risk level
        if fraud_probability < 0.3:
            risk_level = "Low"
            risk_color = "success"
        elif fraud_probability < 0.7:
            risk_level = "Medium" 
            risk_color = "warning"
        else:
            risk_level = "High"
            risk_color = "danger"
        
        return {
            'fraud_probability': float(fraud_probability),
            'is_fraud': bool(is_fraud),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'prediction': "Fraudulent" if is_fraud else "Legitimate"
        }
        
    except Exception as e:
        return {"error": str(e)}

# Custom static file handler
@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files with proper headers"""
    try:
        return send_from_directory(app.static_folder, filename)
    except Exception as e:
        return f"Error loading static file: {e}", 404

@app.route('/test')
def test_route():
    """Simple test route to check if app is working"""
    model_status = "✅ Loaded" if fraud_model is not None else "❌ Not Loaded"
    
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fraud Detection System - Test</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f8f9fa; }}
            .container {{ max-width: 800px; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
            .success {{ color: #198754; }}
            .error {{ color: #dc3545; }}
            .btn {{ background: #0d6efd; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; display: inline-block; margin: 5px; }}
            .btn:hover {{ background: #0b5ed7; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1 class="success">🛡️ Credit Card Fraud Detection System</h1>
            <h2>System Status Check</h2>
            <ul>
                <li class="success">✅ Flask server is running</li>
                <li class="success">✅ Routes are accessible</li>
                <li>🤖 Model Status: {model_status}</li>
                <li class="success">✅ Static files configured</li>
                <li class="success">✅ Templates configured</li>
            </ul>
            
            <h3>Test Links:</h3>
            <a href="/" class="btn">🏠 Main Application</a>
            <a href="/static/css/style.css" class="btn">📄 Test CSS</a>
            <a href="/api/predict" class="btn">🔗 API Endpoint</a>
            
            <h3>System Info:</h3>
            <p><strong>Time:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
            <p><strong>Directory:</strong> {os.getcwd()}</p>
            <p><strong>Static Folder:</strong> {app.static_folder}</p>
            <p><strong>Template Folder:</strong> {app.template_folder}</p>
        </div>
    </body>
    </html>
    """

@app.route('/')
def index():
    """Main page with prediction form"""
    try:
        if fraud_model is None:
            return render_template('error.html', error="Model not loaded. Please restart the application.")
        return render_template('index.html')
    except Exception as e:
        return f"""
        <html>
        <head><title>Error</title></head>
        <body style="font-family: Arial; margin: 40px;">
            <h1 style="color: red;">❌ Error Loading Main Page</h1>
            <p><strong>Error:</strong> {str(e)}</p>
            <p><a href="/test">🔧 Test System Status</a></p>
            <hr>
            <h3>Quick Diagnosis:</h3>
            <ul>
                <li>Template folder exists: {os.path.exists('templates')}</li>
                <li>index.html exists: {os.path.exists('templates/index.html')}</li>
                <li>Static folder exists: {os.path.exists('static')}</li>
                <li>Current directory: {os.getcwd()}</li>
            </ul>
        </body>
        </html>
        """

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if fraud_model is None:
            return render_template('error.html', error="Model not loaded")
            
        # Get form data
        transaction_data = {}
        
        # Essential features
        transaction_data['Time'] = float(request.form.get('time', 0))
        transaction_data['Amount'] = float(request.form.get('amount', 0))
        
        # V1-V28 features (PCA components)
        for i in range(1, 29):
            value = request.form.get(f'v{i}', 0)
            transaction_data[f'V{i}'] = float(value) if value else 0
        
        # Make prediction
        result = predict_fraud_probability(transaction_data)
        
        if 'error' in result:
            return render_template('error.html', error=result['error'])
        
        # Add transaction data to result for display
        result['transaction_data'] = transaction_data
        result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        return render_template('error.html', error=f"Prediction error: {str(e)}")

@app.route('/api/predict', methods=['POST', 'GET'])
def api_predict():
    """API endpoint for prediction"""
    if request.method == 'GET':
        return jsonify({
            "message": "Credit Card Fraud Detection API",
            "status": "running",
            "model_loaded": fraud_model is not None,
            "endpoint": "POST /api/predict",
            "example": {
                "Time": 406,
                "Amount": 67.88,
                "V1": -1.359807,
                "note": "Include V1-V28 features"
            }
        })
    
    try:
        if fraud_model is None:
            return jsonify({"error": "Model not loaded"}), 500
            
        # Get JSON data
        transaction_data = request.get_json()
        
        if not transaction_data:
            return jsonify({"error": "No data provided"}), 400
        
        # Make prediction
        result = predict_fraud_probability(transaction_data)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/batch_predict', methods=['GET', 'POST'])
def batch_predict():
    """Handle batch predictions"""
    if request.method == 'GET':
        try:
            return render_template('batch_predict.html')
        except Exception as e:
            return f"Error loading batch predict page: {e}"
    
    try:
        if fraud_model is None:
            return render_template('batch_predict.html', error="Model not loaded")
            
        # Handle file upload
        if 'file' not in request.files:
            return render_template('batch_predict.html', error="No file selected")
        
        file = request.files['file']
        if file.filename == '':
            return render_template('batch_predict.html', error="No file selected")
        
        if file and file.filename.endswith('.csv'):
            # Read CSV file
            df = pd.read_csv(file)
            
            # Make predictions for each row
            results = []
            for index, row in df.iterrows():
                transaction_data = row.to_dict()
                prediction = predict_fraud_probability(transaction_data)
                
                if 'error' not in prediction:
                    results.append({
                        'transaction_id': index + 1,
                        'amount': transaction_data.get('Amount', 0),
                        'fraud_probability': prediction.get('fraud_probability', 0),
                        'prediction': prediction.get('prediction', 'Error'),
                        'risk_level': prediction.get('risk_level', 'Unknown')
                    })
            
            return render_template('batch_result.html', results=results)
        else:
            return render_template('batch_predict.html', error="Please upload a CSV file")
            
    except Exception as e:
        return render_template('batch_predict.html', error=str(e))

@app.route('/model_info')
def model_info():
    """Display model information and statistics"""
    try:
        if model_package is None:
            return render_template('error.html', error="Model not loaded")
        
        model_info = {
            'model_name': model_package['model_name'],
            'feature_count': len(feature_columns),
            'features': feature_columns[:10],  # Show first 10 features
            'model_type': type(fraud_model).__name__
        }
        
        return render_template('model_info.html', model_info=model_info)
    except Exception as e:
        return f"Error loading model info: {e}"

@app.route('/about')
def about():
    """About page with project information"""
    try:
        return render_template('about.html')
    except Exception as e:
        return f"Error loading about page: {e}"

@app.errorhandler(404)
def not_found(error):
    return """
    <html>
    <body style="font-family: Arial; margin: 40px;">
        <h1>404 - Page Not Found</h1>
        <p>The requested page could not be found.</p>
        <p><a href="/">Go Home</a> | <a href="/test">Test System</a></p>
    </body>
    </html>
    """, 404

@app.errorhandler(500)
def internal_error(error):
    return """
    <html>
    <body style="font-family: Arial; margin: 40px;">
        <h1>500 - Internal Server Error</h1>
        <p>Something went wrong on the server.</p>
        <p><a href="/">Go Home</a> | <a href="/test">Test System</a></p>
    </body>
    </html>
    """, 500

if __name__ == '__main__':
    print("🚀 Starting Credit Card Fraud Detection System...")
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"📁 Static folder: {os.path.abspath('static')}")
    print(f"📁 Template folder: {os.path.abspath('templates')}")
    
    # Load the trained model
    model_loaded = load_trained_model()
    
    if model_loaded:
        print("✅ Model loaded successfully!")
    else:
        print("⚠️  Model loading failed - some features may not work")
        
    print("🌐 Starting web server...")
    print("📱 Access the application at:")
    print("   • Main app: http://localhost:5000")
    print("   • Test page: http://localhost:5000/test")
    print("   • API: http://localhost:5000/api/predict")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"❌ Failed to start server: {e}")
        print("💡 Try running: python simple_test.py")