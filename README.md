# AI Legal Advisor - ML Model Service

Python Flask API with AI/ML models for legal advice generation.

## 🚀 Features

- Legal advice generation using ML models
- Dataset-based legal information retrieval
- Google Gemini AI fallback for complex queries
- Mappls integration for nearby legal services
- Sentence-BERT embeddings for semantic search
- Hybrid classification system

## 📋 Prerequisites

- Python 3.8+
- pip
- Virtual environment (recommended)

## 🛠️ Installation

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment file and configure
cp .env.example .env
```

## ⚙️ Configuration

Edit `.env` file with your API keys:

```env
# Google Gemini API Key
KEY=your_gemini_api_key_here

# Mappls API Credentials
MAPPLS_CLIENT_ID=your_mappls_client_id
MAPPLS_CLIENT_SECRET=your_mappls_client_secret

# Flask Configuration
FLASK_ENV=development
FLASK_DEBUG=True
```

## 🏃 Running the Application

### Development Mode
```bash
python app.py
```
The API will run on `http://localhost:5002`

### Production Mode
```bash
# Use gunicorn for production
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5002 app:app
```

## 📁 Project Structure

```
Model/
├── app.py                  # Flask API server
├── advisor_core.py         # ML model & legal advisor logic
├── maps_service.py         # Mappls integration
├── Legal_Dataset.csv       # Legal knowledge base
├── legal_embeddings.pkl    # Cached embeddings
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (not in git)
└── .env.example           # Environment template
```

## 🔗 API Endpoints

- `GET /` - API status and information
- `POST /api/advice` - Get legal advice for a query
- `GET /api/nearby_legal_services` - Find nearby legal services

### Example Request
```bash
curl -X POST http://localhost:5002/api/advice \
  -H "Content-Type: application/json" \
  -d '{"query": "What are my rights if my landlord is not returning my security deposit?"}'
```

## 📦 Main Dependencies

- Flask & Flask-CORS
- Google Generative AI (Gemini)
- Sentence Transformers
- Scikit-learn
- PyTorch
- Pandas
- NLTK
- Requests

## 🤖 ML Models Used

1. **Sentence-BERT** (all-MiniLM-L6-v2) - Semantic embeddings
2. **Logistic Regression** - Category classification
3. **Google Gemini** - Fallback for complex queries
4. **Hybrid Scoring** - Cosine similarity + keyword matching

## 🚢 Deployment

### Railway
```bash
# Install Railway CLI
npm install -g @railway/cli

# Deploy
railway up
```

### Render
```bash
# Create render.yaml and deploy via dashboard
```

### PythonAnywhere
1. Upload files to PythonAnywhere
2. Create a web app with Flask
3. Configure WSGI file
4. Set environment variables

## 🔐 Environment Variables

- `KEY` - Google Gemini API key
- `MAPPLS_CLIENT_ID` - Mappls client ID
- `MAPPLS_CLIENT_SECRET` - Mappls client secret
- `PORT` - Flask server port (default: 5002)

## 📝 Data Files

- `Legal_Dataset.csv` - Contains legal Q&A, sections, and remedies
- `legal_embeddings.pkl` - Cached SBERT embeddings (auto-generated)

## 🧠 How It Works

1. User query is cleaned and lemmatized
2. Category predicted using TF-IDF + Logistic Regression
3. Semantic search finds best matching legal case
4. If confidence < 65%, Gemini AI generates response
5. Structured JSON response returned

## 📝 License

MIT

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request
