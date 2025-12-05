from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from advisor_core import LegalAdvisorPro
from maps_service import get_nearby_legal_services

# ---------------- INIT ----------------
advisor = LegalAdvisorPro()

app = Flask(__name__)
CORS(app)


def detect_service_type(user_query: str) -> str:
    """Infer the type of legal service based on user's query text."""
    query = user_query.lower()

    if any(word in query for word in ["rape", "sexual", "molest", "assault", "harass"]):
        return "women police station"
    elif any(word in query for word in ["rob", "threat", "kill", "attack", "violence", "murder", "stolen", "fraud", "scam"]):
        return "police station"
    elif any(word in query for word in ["tenant", "property", "land", "dispute", "agreement", "contract", "lawyer"]):
        return "lawyer"
    elif any(word in query for word in ["court", "judge", "case", "trial", "petition", "bail"]):
        return "court"
    elif any(word in query for word in ["cyber", "hack", "online", "phishing", "digital", "facebook", "instagram"]):
        return "cyber crime police"
    elif any(word in query for word in ["legal aid", "help", "advice", "ngo"]):
        return "legal aid centre"
    else:
        return "lawyer"  # Default search if uncertain


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "AI Legal Advisor API Running 🚀",
        "version": "v15",
        "mode": "Hybrid (Dataset + Gemini)",
        "endpoints": [
            "/api/advice",
            "/api/nearby_legal_services"
        ]
    })


@app.route("/api/advice", methods=["POST"])
def api_advice():
    """Return structured legal advice in JSON format."""
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Missing 'query'"}), 400

    response = advisor.get_response(query)

    if not response:
        return jsonify({"error": "Unable to process query"}), 500

    return jsonify(response)


@app.route("/api/nearby_legal_services", methods=["GET"])
def api_nearby_services():
    """
    Smart API to fetch nearby legal services using user's real location.
    Automatically detects service type (police/lawyer/court) from query.
    """
    query_text = request.args.get("query", "legal help")
    lat = request.args.get("lat")
    lng = request.args.get("lng")

    if not lat or not lng:
        location = "19.0760,72.8777"
    else:
        location = f"{lat},{lng}"

    service_type = detect_service_type(query_text)
    results = get_nearby_legal_services(service_type, location)
    return jsonify(results)



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=False)
