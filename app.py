from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables from local .env if present
load_dotenv()

app = Flask(__name__)

# Enable Cross-Origin Resource Sharing (CORS) so your React frontend can talk to it safely
CORS(app)

# API CREDENTIALS
groq_api_key = os.getenv("GROQ_API_KEY")

# Dynamic directory path routing to prevent path failures on cloud Linux servers
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "heart_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

model = None
scaler = None
llm = None


# CORE SYSTEM INITIALIZATION
def initialize_system():
    """Loads the ML assets and wakes up the fast Groq text generator."""
    global model, scaler, llm
    try:
        print("📥 Loading Machine Learning assets from disk...")
        with open(MODEL_PATH, "rb") as model_file:
            model = pickle.load(model_file)
        with open(SCALER_PATH, "rb") as scaler_file:
            scaler = pickle.load(scaler_file)
        print("✅ ML assets successfully loaded into system memory.")
        
        print("⚡ Waking up Groq Cloud LPUs (llama-3.3-70b-versatile)...")
        # Explicitly passing the API key variable ensures LangChain connects perfectly
        llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.3,
            groq_api_key=groq_api_key
        )
        print("✅ Core LLM linked successfully.")
    except Exception as e:
        print(f"❌ Core system initialization failed: {e}")

# Bootstrap components on system boot
initialize_system()


# API GATEWAY ROUTING
@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "llm_ready": llm is not None
    }), 200

@app.route("/api/predict", methods=["POST"])
def predict_and_explain():
    if model is None or scaler is None:
        return jsonify({"error": "ML engine assets are uninitialized."}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Missing input data payload."}), 400

        # Exact sequence your model expects
        feature_sequence = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
            'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]
        
        raw_values = [float(data.get(feature, 0.0)) for feature in feature_sequence]
        
        # 1. RUN MACHINE LEARNING PREDICTION
        input_array = np.array([raw_values])
        scaled_array = scaler.transform(input_array)
        probabilities = model.predict_proba(scaled_array)[0]
        heart_attack_percentage = round(probabilities[1] * 100, 2)
        risk_level = "Low" if heart_attack_percentage < 40 else "Moderate" if heart_attack_percentage < 75 else "High"

        # 2. EVALUATE CRITICAL BIOMARKERS FOR CONTEXT
        clinical_flags = []
        if float(data.get('chol', 0)) > 240: clinical_flags.append("High Cholesterol")
        if float(data.get('trestbps', 0)) > 140: clinical_flags.append("High Blood Pressure")
        if float(data.get('oldpeak', 0)) > 2.0: clinical_flags.append("Significant ECG ST-segment changes")
        
        flags_string = ", ".join(clinical_flags) if clinical_flags else "Standard baseline ranges"

        # 3. DIRECT STANDARD PROMPTING (NO RAG)
        ai_analysis_report = "LLM Generation engine bypassed."
        
        if llm:
            prompt_template = PromptTemplate.from_template(
                """You are the ClearPulse AI Assistant—an expert heart health system.
                A patient has completed a cardiovascular diagnostic checkup with the following core results:
                - Machine Learning Calculated Risk: {risk_percentage}% correlation to advanced heart complications.
                - Classification Category: {risk_level} Risk.
                - Notable Flagged Biomarkers: {flags}

                Based on these medical data metrics, write a direct, highly concise summary for the patient explaining:
                1. What a {risk_percentage}% risk score means in plain terms.
                2. Immediate baseline preventative lifestyle modifications (e.g., diet/activity adjustments).
                3. A clear warning message outlining when they should seek an urgent checkup with a real cardiologist.
                
                Keep the text informative, clear, and professional. Wrap up your response in 3 brief paragraphs maximum."""
            )
            
            final_prompt = prompt_template.format(
                risk_percentage=heart_attack_percentage,
                risk_level=risk_level,
                flags=flags_string
            )
            
            response = llm.invoke(final_prompt)
            ai_analysis_report = response.content

        return jsonify({
            "success": True,
            "risk_percentage": heart_attack_percentage,
            "risk_status": risk_level,
            "biomarker_flags": clinical_flags,
            "ai_analysis": ai_analysis_report
        }), 200

    except Exception as e:
        print(f"❌ Processing fault: {e}")
        return jsonify({"error": "Internal computation fault.", "details": str(e)}), 500

# This handles both local testing and production environment port assignments smoothly
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)