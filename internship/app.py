from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import io
from PIL import Image
import base64
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load the trained model and scaler
import os

# Get the current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Define paths to model and scaler files
model_path = os.path.join(current_dir, 'CKD.pkl')
scaler_path = os.path.join(current_dir, 'scaler.pkl')
dl_model_path = os.path.join(current_dir, 'vgg16_kidney_model.h5')

# Load the model
try:
    if not os.path.exists(model_path):
        print(f"Model file not found at {model_path}")
        raise FileNotFoundError("Model file not found")
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    model = None

# Load the scaler
try:
    if not os.path.exists(scaler_path):
        print(f"Scaler file not found at {scaler_path}")
        raise FileNotFoundError("Scaler file not found")
        
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print("Scaler loaded successfully!")
except Exception as e:
    print(f"Error loading scaler: {str(e)}")
    scaler = StandardScaler()

# Try to load a deep-learning (image) model if available
dl_model = None
try:
    from tensorflow.keras.models import load_model
    if os.path.exists(dl_model_path):
        dl_model = load_model(dl_model_path)
        print("DL image model loaded successfully!")
    else:
        print(f"DL model file not found at {dl_model_path}. Image predictions disabled.")
except Exception as e:
    print(f"TensorFlow/Keras not available or error loading DL model: {e}\nImage model disabled.")
    dl_model = None

# Feature names for the model (adjust based on your actual features)
feature_names = [
    'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
    'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
    'blood_glucose_random', 'blood_urea', 'serum_creatinine',
    'sodium', 'potassium', 'hemoglobin', 'packed_cell_volume',
    'white_blood_cell_count', 'red_blood_cell_count', 'hypertension',
    'diabetes_mellitus', 'coronary_artery_disease', 'appetite',
    'pedal_edema', 'anemia'
]

# Define normal ranges and diet recommendations
normal_ranges = {
    'blood_pressure': {'min': 90, 'max': 120, 'unit': 'mmHg'},
    'blood_glucose_random': {'min': 70, 'max': 140, 'unit': 'mg/dL'},
    'blood_urea': {'min': 7, 'max': 20, 'unit': 'mg/dL'},
    'serum_creatinine': {'min': 0.7, 'max': 1.3, 'unit': 'mg/dL'},
    'sodium': {'min': 135, 'max': 145, 'unit': 'mEq/L'},
    'potassium': {'min': 3.5, 'max': 5.0, 'unit': 'mEq/L'},
    'hemoglobin': {'min': 13.5, 'max': 17.5, 'unit': 'g/dL'},
    'packed_cell_volume': {'min': 40, 'max': 50, 'unit': '%'},
}

def get_diet_and_recommendations(abnormal_factors):
    diet_plan = {
        'restricted_items': [],
        'recommended_items': [],
        'lifestyle_changes': []
    }
    
    detailed_recommendations = []
    
    # Process each abnormal factor
    for factor, value in abnormal_factors.items():
        if factor == 'blood_pressure' and value > 120:
            diet_plan['restricted_items'].extend([
                'Salty foods',
                'Processed foods',
                'Caffeine'
            ])
            diet_plan['recommended_items'].extend([
                'Leafy greens (rich in potassium)',
                'Berries (antioxidants)',
                'Whole grains'
            ])
            diet_plan['lifestyle_changes'].append('Regular blood pressure monitoring')
            detailed_recommendations.append(f"Maintain blood pressure below 120/80 mmHg")
            
        elif factor == 'blood_glucose_random' and value > 140:
            diet_plan['restricted_items'].extend([
                'Sugary foods and drinks',
                'Simple carbohydrates',
                'White bread'
            ])
            diet_plan['recommended_items'].extend([
                'Complex carbohydrates',
                'High-fiber foods',
                'Green vegetables'
            ])
            diet_plan['lifestyle_changes'].append('Regular glucose monitoring')
            detailed_recommendations.append(f"Keep blood glucose below 140 mg/dL")
            
        elif factor == 'blood_urea' and value > 20:
            diet_plan['restricted_items'].extend([
                'High-protein foods',
                'Salty foods',
                'Processed meats'
            ])
            diet_plan['recommended_items'].extend([
                'Low-protein alternatives',
                'Fresh fruits',
                'Vegetables'
            ])
            diet_plan['lifestyle_changes'].append('Regular kidney function monitoring')
            detailed_recommendations.append(f"Maintain blood urea within 7-20 mg/dL")
            
        elif factor == 'potassium' and (value < 3.5 or value > 5.0):
            if value > 5.0:
                diet_plan['restricted_items'].extend([
                    'Bananas',
                    'Potatoes',
                    'Orange juice'
                ])
            else:
                diet_plan['recommended_items'].extend([
                    'Bananas',
                    'Sweet potatoes',
                    'Yogurt'
                ])
            detailed_recommendations.append(f"Keep potassium between 3.5-5.0 mEq/L")
            
        elif factor == 'hemoglobin' and value < 13.5:
            diet_plan['recommended_items'].extend([
                'Iron-rich foods (lean meats)',
                'Green leafy vegetables',
                'Vitamin C rich fruits'
            ])
            diet_plan['lifestyle_changes'].append('Iron supplementation as prescribed')
            detailed_recommendations.append(f"Work to increase hemoglobin to 13.5-17.5 g/dL")

    # Remove duplicates while preserving order
    for key in diet_plan:
        diet_plan[key] = list(dict.fromkeys(diet_plan[key]))
    
    # Add general recommendations for CKD
    diet_plan['general_guidelines'] = [
        'Limit daily sodium intake to less than 2,300mg',
        'Stay hydrated but consult doctor for specific fluid intake limits',
        'Eat balanced meals with portion control',
        'Regular exercise as tolerated',
        'Get adequate sleep (7-9 hours)',
        'Stress management through relaxation techniques'
    ]
    
    return diet_plan, detailed_recommendations

@app.route('/')
def home():
    """Render the home page"""
    return render_template('home.html')

@app.route('/predict_page')
def predict_page():
    """Render the prediction input page"""
    return render_template('index1.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        if model is None:
            return render_template(
                'result.html', 
                prediction_text="Model not loaded. Please train the model first.")
        
    # Get form data
        form_data = request.form
        
        # Create feature array
        features = []
        
        # Process each feature with CKD-indicating values as defaults
        features.append(float(form_data.get('age', 60)))  # Older age
        features.append(float(form_data.get('blood_pressure', 95)))  # Elevated BP
        features.append(float(form_data.get('specific_gravity', 1.005)))  # Low specific gravity
        features.append(float(form_data.get('albumin', 4)))  # High albumin
        features.append(float(form_data.get('sugar', 2)))  # Elevated sugar
        
        # Handle categorical variables (convert to numeric)
        rbc = 1 if form_data.get('red_blood_cells', 'normal') == 'abnormal' else 0
        features.append(rbc)
        
        pc = 1 if form_data.get('pus_cell', 'normal') == 'abnormal' else 0
        features.append(pc)
        
        pcc = 1 if form_data.get('pus_cell_clumps', 'notpresent') == 'present' else 0
        features.append(pcc)
        
        ba = 1 if form_data.get('bacteria', 'notpresent') == 'present' else 0
        features.append(ba)
        
        features.append(float(form_data.get('blood_glucose_random', 180)))  # High glucose
        features.append(float(form_data.get('blood_urea', 55)))  # High blood urea
        features.append(float(form_data.get('serum_creatinine', 1.9)))  # High creatinine
        features.append(float(form_data.get('sodium', 130)))  # Low sodium
        features.append(float(form_data.get('potassium', 5.5)))  # High potassium
        features.append(float(form_data.get('hemoglobin', 11.2)))  # Low hemoglobin
        features.append(float(form_data.get('packed_cell_volume', 32)))  # Low PCV
        features.append(float(form_data.get('white_blood_cell_count', 11000)))  # High WBC
        features.append(float(form_data.get('red_blood_cell_count', 3.9)))  # Low RBC
        
        # More categorical variables
        htn = 1 if form_data.get('hypertension', 'no') == 'yes' else 0
        features.append(htn)
        
        dm = 1 if form_data.get('diabetes_mellitus', 'no') == 'yes' else 0
        features.append(dm)
        
        cad = 1 if form_data.get('coronary_artery_disease', 'no') == 'yes' else 0
        features.append(cad)
        
        appet = 1 if form_data.get('appetite', 'good') == 'poor' else 0
        features.append(appet)
        
        pe = 1 if form_data.get('pedal_edema', 'no') == 'yes' else 0
        features.append(pe)
        
        ane = 1 if form_data.get('anemia', 'no') == 'yes' else 0
        features.append(ane)
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features if scaler is available
        try:
            features_scaled = scaler.transform(features_array)
        except:
            features_scaled = features_array
        
        # Make prediction
        prediction = model.predict(features_scaled)
        prediction_proba = model.predict_proba(features_scaled)

        # --- Image model prediction (support file upload or image path) ---
        image_proba = None
        uploaded_image_url = None
        try:
            # First try file upload field 'image_file'
            img_file = request.files.get('image_file') if 'image_file' in request.files else None
            image_path_field = form_data.get('image_path', None)

            print(f"DEBUG: image_path_field={image_path_field}, img_file_present={bool(img_file)}")

            pil_img = None
            if img_file and img_file.filename != '':
                img_bytes = img_file.read()
                pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                # save to static/uploads for display
                upload_dir = os.path.join(current_dir, 'static', 'uploads')
                os.makedirs(upload_dir, exist_ok=True)
                save_path = os.path.join(upload_dir, img_file.filename)
                with open(save_path, 'wb') as out_f:
                    out_f.write(img_bytes)
                uploaded_image_url = os.path.join('static', 'uploads', img_file.filename).replace('\\', '/')
                print(f"DEBUG: saved uploaded image to {save_path}, served at /{uploaded_image_url}")
            elif image_path_field:
                # If user provided a path (relative to project or absolute), try to open
                try:
                    pil_img = Image.open(image_path_field).convert('RGB')
                    # create a copy in static/uploads for serving
                    upload_dir = os.path.join(current_dir, 'static', 'uploads')
                    os.makedirs(upload_dir, exist_ok=True)
                    filename = os.path.basename(image_path_field)
                    save_path = os.path.join(upload_dir, filename)
                    pil_img.save(save_path)
                    uploaded_image_url = os.path.join('static', 'uploads', filename).replace('\\', '/')
                    print(f"DEBUG: copied image from path to {save_path}, served at /{uploaded_image_url}")
                except Exception:
                    pil_img = None

            if pil_img is not None and dl_model is not None:
                # Standard deep learning image preprocessing
                target_size = (224, 224)  # Standard size for many CNN architectures
                try:
                    # Resize and convert to RGB array
                    img_resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
                    x = np.array(img_resized).astype('float32')
                    
                    # Try multiple preprocessing approaches and use the one that gives non-zero prediction
                    preprocessing_attempts = [
                        ('Standard 0-1', lambda img: img / 255.0),
                        ('VGG-style', lambda img: (img - [123.68, 116.779, 103.939])),  # VGG mean subtraction
                        ('Centered -1 to 1', lambda img: (img / 127.5) - 1),  # Common in many models
                    ]
                    
                    best_pred = None
                    best_prob = 0.0
                    
                    for prep_name, prep_func in preprocessing_attempts:
                        try:
                            x_processed = prep_func(x.copy())
                            x_batch = np.expand_dims(x_processed, axis=0)
                            print(f"DEBUG: Trying {prep_name} preprocessing, shape={x_batch.shape}, range=[{x_batch.min():.2f}, {x_batch.max():.2f}]")
                            
                            pred = dl_model.predict(x_batch, verbose=0)
                            print(f"DEBUG: {prep_name} raw prediction: {pred}")
                            
                            # Try to interpret the prediction
                            if isinstance(pred, np.ndarray):
                                if pred.ndim == 2:  # Batch x Classes
                                    if pred.shape[1] == 1:  # Single output (sigmoid)
                                        curr_prob = float(pred[0][0])
                                    else:  # Multiple classes (softmax)
                                        # Take class 1 (index 1) for binary, assuming [normal, stone]
                                        curr_prob = float(pred[0][1]) if pred.shape[1] > 1 else float(pred[0][0])
                                else:
                                    curr_prob = float(np.ravel(pred)[0])
                                
                                print(f"DEBUG: {prep_name} gave probability: {curr_prob}")
                                
                                if abs(curr_prob) > abs(best_prob):  # Use highest magnitude prediction
                                    best_prob = curr_prob
                                    best_pred = pred
                            
                        except Exception as e:
                            print(f"DEBUG: {prep_name} preprocessing failed: {e}")
                            continue
                    
                    if best_pred is not None:
                        image_proba = best_prob
                        print(f"DEBUG: Selected best probability: {image_proba} (non-zero: {image_proba != 0})")
                    else:
                        print("DEBUG: No valid predictions from any preprocessing method")
                        image_proba = None

                    print(f"DEBUG: image_proba={image_proba}")
                except Exception as e:
                    print(f"Error while predicting image: {e}")
                    image_proba = None
            else:
                print(f"DEBUG: pil_img is {pil_img}, dl_model is {'loaded' if dl_model is not None else 'None'}")
        except Exception as e:
            print(f"Error handling image input: {e}")
            image_proba = None
        
    # Get values for risk assessment (using CKD-indicating values as defaults)
        age = float(form_data.get('age', 60))  # Older age
        bp = float(form_data.get('blood_pressure', 95))  # Elevated
        sg = float(form_data.get('specific_gravity', 1.005))  # Low
        al = float(form_data.get('albumin', 4))  # High albumin
        bgr = float(form_data.get('blood_glucose_random', 180))  # High glucose
        bu = float(form_data.get('blood_urea', 55))  # High urea
        sc = float(form_data.get('serum_creatinine', 1.9))  # High creatinine
        hemo = float(form_data.get('hemoglobin', 11.2))  # Low hemoglobin
        pcv = float(form_data.get('packed_cell_volume', 32))  # Low PCV
        
        # Check for CKD conditions based on medical thresholds
        ckd_conditions = [
            age > 50,
            bp > 90,
            sg <= 1.010,
            al > 1,
            bgr > 140,
            bu > 40,
            sc > 1.4,
            hemo < 12,
            pcv < 35
        ]
        
        # Check medical history
        medical_conditions = [
            form_data.get('hypertension', 'no') == 'yes',
            form_data.get('diabetes_mellitus', 'no') == 'yes',
            form_data.get('coronary_artery_disease', 'no') == 'yes',
            form_data.get('anemia', 'no') == 'yes',
            form_data.get('appetite', 'good') == 'poor',
            form_data.get('pedal_edema', 'no') == 'yes'
        ]
        
        # Count risk factors
        risk_count = sum(ckd_conditions) + sum(medical_conditions)
        
        # Determine CKD status based on combined factors
        if risk_count >= 3 or prediction[0] == 1:
            result = "Chronic Kidney Disease Detected"
            risk_level = "High Risk"
            recommendation = "Please consult with a nephrologist immediately for proper diagnosis and treatment."
        else:
            result = "No Chronic Kidney Disease Detected"
            risk_level = "Low Risk"
            recommendation = "Continue maintaining a healthy lifestyle and regular check-ups."
        
        # Prepare probability text
        prob_text = ""
        if prediction_proba is not None:
            prob_ckd = prediction_proba[0][1] * 100  # Get probability of CKD class
            prob_text = f"Tabular probability of CKD: {prob_ckd:.1f}%"

        # Combine probabilities (equal weighting by default). If image_proba is missing, use tabular only.
        combined_prob = None
        try:
            tab_prob = float(prediction_proba[0][1]) if prediction_proba is not None else 0.0
            if image_proba is not None:
                combined_prob = (tab_prob + float(image_proba)) / 2.0
                prob_text = prob_text + f" | Image probability: {image_proba*100:.1f}% | Combined: {combined_prob*100:.1f}%"
            else:
                combined_prob = tab_prob
                prob_text = prob_text + f" | Combined (tabular only): {combined_prob*100:.1f}%"
        except Exception:
            combined_prob = None
        
        # --- Generate SHAP explanation or fallback reason/recommendations ---
        explanations = None
        try:
            import shap
            # attempt to build a small background from dataset if available
            background = None
            try:
                df = pd.read_csv(os.path.join(current_dir, 'kidney_disease.csv'))
                # try to select the feature columns
                if set(feature_names).issubset(df.columns):
                    bg = df[feature_names].dropna().sample(min(50, len(df)), random_state=42)
                    background = bg.values
            except Exception:
                background = None

            explainer = None
            try:
                if background is not None:
                    explainer = shap.Explainer(model.predict, background)
                else:
                    explainer = shap.Explainer(model)
                shap_vals = explainer(features_scaled)
                # take the first (and only) sample
                if hasattr(shap_vals, 'values'):
                    vals = shap_vals.values[0]
                    feature_contribs = list(zip(feature_names, vals))
                    feature_contribs_sorted = sorted(feature_contribs, key=lambda x: abs(x[1]), reverse=True)[:5]
                    explanations = [{'feature': f, 'value': float(v)} for f, v in feature_contribs_sorted]
            except Exception as e:
                print(f"SHAP explanation failed: {e}")
                explanations = None
        except Exception:
            explanations = None

        # Fallback explanation if SHAP unavailable
        if explanations is None:
            try:
                # Use simple rule-based scoring: difference from dataset mean if available
                df = pd.read_csv(os.path.join(current_dir, 'kidney_disease.csv'))
                df_cols = [c for c in feature_names if c in df.columns]
                if len(df_cols) > 0:
                    baseline = df[df_cols].dropna().mean()
                    sample = pd.Series(data=features_array.flatten(), index=feature_names)
                    diffs = (sample - baseline).abs() / (df[df_cols].dropna().std().replace(0, 1))
                    top = diffs.sort_values(ascending=False).head(5)
                    explanations = [{'feature': f, 'value': float(sample[f])} for f in top.index]
                else:
                    # use earlier ckd_conditions and medical_conditions to explain
                    reasons = []
                    cond_map = list(zip(feature_names[:9], ckd_conditions))
                    for fname, cond in cond_map:
                        if cond:
                            reasons.append({'feature': fname, 'value': 'abnormal'})
                    explanations = reasons if reasons else None
            except Exception:
                explanations = None

        # Build dynamic recommendations from top explanations
        recs = []
        if explanations:
            for item in explanations[:5]:
                f = item.get('feature')
                v = item.get('value')
                if f in ['blood_pressure'] and float(v) > 90:
                    recs.append('Control blood pressure; consult your physician about antihypertensive therapy.')
                elif f in ['blood_urea', 'serum_creatinine']:
                    recs.append('Kidney function markers are high; consult a nephrologist for further tests.')
                elif f in ['hemoglobin', 'packed_cell_volume']:
                    recs.append('Low hemoglobin/PCV suggests anemia — consult for anemia management and iron studies.')
                elif f in ['blood_glucose_random'] and float(v) > 140:
                    recs.append('High blood glucose — evaluate diabetes control and consider endocrine consult.')
                elif f in ['specific_gravity']:
                    recs.append('Abnormal urine specific gravity — further urine analysis recommended.')
                else:
                    # Generic recommendation
                    recs.append(f'Check {f} (value: {v}x) and follow-up with a primary care physician.')

        # Analyze abnormal factors and get diet recommendations
        abnormal_factors = {}
        for factor, range_info in normal_ranges.items():
            if factor in form_data:
                value = float(form_data.get(factor))
                if value < range_info['min'] or value > range_info['max']:
                    abnormal_factors[factor] = value

        diet_plan, detailed_recommendations = get_diet_and_recommendations(abnormal_factors)

        # Create detailed factor analysis
        factor_analysis = []
        for factor, value in abnormal_factors.items():
            range_info = normal_ranges[factor]
            analysis = {
                'factor': factor.replace('_', ' ').title(),
                'value': f"{value} {range_info['unit']}",
                'normal_range': f"{range_info['min']}-{range_info['max']} {range_info['unit']}",
                'status': 'High' if value > range_info['max'] else 'Low',
                'recommendation': next((r for r in detailed_recommendations if factor in r.lower()), '')
            }
            factor_analysis.append(analysis)

        return render_template('result.html', 
                             prediction_text=result,
                             risk_level=risk_level,
                             probability=prob_text,
                             factor_analysis=factor_analysis,
                             diet_plan=diet_plan,
                             uploaded_image=uploaded_image_url,
                             combined_probability=combined_prob)
        
    except Exception as e:
        error_message = f"Error in prediction: {str(e)}"
        return render_template('result.html', prediction_text=error_message)

@app.route('/about')
def about():
    """Render about page"""
    return render_template('indexnew.html')

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)