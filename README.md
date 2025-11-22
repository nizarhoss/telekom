# Telecom 10-K Analyzer

AI-powered question-answering system for analyzing telecom industry 10-K annual reports using semantic search and natural language processing.

## 🎯 Overview

This Streamlit application provides an intelligent interface for querying and analyzing SEC 10-K filings from major telecommunications companies. Using LlamaIndex and OpenAI's language models, it enables natural language questions about financial data, risk factors, business strategies, and other information contained in annual reports.

## ✨ Features

- **Semantic Search**: Vector-based search across multiple 10-K filings
- **Natural Language Queries**: Ask questions in plain English
- **Source Attribution**: View the source documents used to generate answers
- **Rate Limiting**: Built-in protection against API abuse
- **Input Validation**: Sanitized queries to prevent injection attacks
- **Query History**: Track your questions within the session
- **Example Queries**: Quick-start buttons with common questions

## 📊 Data Coverage

The application includes 10-K annual reports from:
- **T-Mobile (TMUS)**
- **AT&T (T)**
- **Verizon (VZ)**
- **EchoStar (SATS)**

Data is sourced from the SEC EDGAR API and pre-processed into a vector index for fast retrieval.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd telekom
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key (choose one method):

   **Option A: Environment Variable**
   ```bash
   export OPENAI_API_KEY="sk-your-api-key-here"
   ```

   **Option B: Streamlit Secrets**
   Create `.streamlit/secrets.toml`:
   ```toml
   OPENAI_API_KEY = "sk-your-api-key-here"
   ```

### Running the Application

```bash
streamlit run streamlit_app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## 📖 Usage

1. **Enter a Question**: Type your question in the text area or click one of the example queries
2. **Submit**: Click "Submit Query" to process your question
3. **View Results**: Read the AI-generated response based on the 10-K filings
4. **Check Sources**: Expand "View Source Documents" to see the relevant text excerpts used

### Example Questions

- "What are T-Mobile's main risk factors?"
- "Compare revenue growth across companies"
- "What are Verizon's 5G investments?"
- "What is AT&T's debt situation?"
- "What are EchoStar's business segments?"

## 🏗️ Project Structure

```
telekom/
├── streamlit_app.py           # Main application
├── index_10k_storage/         # Pre-built vector index
│   ├── default__vector_store.json
│   ├── docstore.json
│   └── index_store.json
├── logo.png                   # Application logo
├── requirements.txt           # Production dependencies
├── requirements-dev.txt       # Development dependencies
├── tests/                     # Test suite
│   └── test_app.py
├── .github/                   # CI/CD configuration
│   └── workflows/
│       └── ci.yml
└── README.md                  # This file
```

## 🔧 Configuration

### Rate Limiting

By default, the application limits users to 10 queries per minute. Modify this in `streamlit_app.py`:

```python
QUERIES_PER_MINUTE = 10  # Change this value
```

### Query Length

Maximum query length is 1000 characters. Modify in `streamlit_app.py`:

```python
MAX_QUERY_LENGTH = 1000  # Change this value
```

## 🧪 Development

### Installing Development Dependencies

```bash
pip install -r requirements-dev.txt
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=term-missing

# Run specific test file
pytest tests/test_app.py
```

### Code Quality

```bash
# Format code
black streamlit_app.py

# Lint code
ruff check .

# Type checking
mypy streamlit_app.py
```

## 🔒 Security

- **API Key Protection**: API keys are never committed to version control
- **Input Validation**: All user queries are sanitized before processing
- **Rate Limiting**: Prevents abuse and excessive API usage
- **Error Handling**: Graceful error messages without exposing sensitive information

## 📝 Logging

Application logs are written to `app.log` and stdout. Log entries include:
- Application startup/shutdown
- Query processing (with sanitized content)
- Errors and warnings
- Performance metrics

## 🚢 Deployment

### Streamlit Cloud

1. Push your code to GitHub
2. Connect your repository to [Streamlit Cloud](https://streamlit.io/cloud)
3. Add your `OPENAI_API_KEY` to Streamlit secrets
4. Deploy!

### Docker (Optional)

```bash
# Build image
docker build -t telecom-analyzer .

# Run container
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-your-key telecom-analyzer
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

© 2025 Nizar Hoss. All rights reserved.

## 🙏 Acknowledgments

- **LlamaIndex**: For the vector indexing and retrieval framework
- **OpenAI**: For GPT models and embeddings
- **Streamlit**: For the web application framework
- **SEC EDGAR**: For providing public access to 10-K filings

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

## 🔮 Future Enhancements

Potential extensions of this architecture:

- **Voice Integration**: Use Whisper API to transcribe customer service calls
- **Multi-language Support**: Analyze documents in different languages
- **Comparative Analysis**: Side-by-side company comparisons
- **Time-series Analysis**: Track metrics across multiple years
- **Custom Document Upload**: Allow users to upload their own documents
- **Export Functionality**: Download responses as PDF or CSV
