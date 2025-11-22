"""
Telecom 10-K Analyzer - AI-powered question-answering system for telecom industry filings.

This Streamlit application provides semantic search capabilities across 10-K annual reports
from major telecommunications companies using LlamaIndex and OpenAI.
"""

import streamlit as st
import os
import sys
import time
import logging
from typing import Optional, Tuple, List, Dict, Any
from llama_index.core import StorageContext, load_index_from_storage, VectorStoreIndex

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants
INDEX_STORAGE_DIR = "index_10k_storage"
LOGO_PATH = "logo.png"
MAX_QUERY_LENGTH = 1000
QUERIES_PER_MINUTE = 10
DEFAULT_QUERY_PLACEHOLDER = "For example: What are the main risk factors faced by T-Mobile?"

# Set page configuration
st.set_page_config(
    page_title="Telecom 10-K Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS to improve the appearance
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #888888;
        margin-bottom: 2rem;
    }
    .stApp > header {
        background-color: transparent;
    }
    .stTextArea label {
        font-size: 1.1rem;
        font-weight: 600;
    }
    .info-header {
        font-size: 1.8rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-subheader {
        font-size: 1.3rem;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }
    .footer {
        margin-top: 3rem;
        text-align: center;
        color: #888888;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# Set environment variables to avoid tiktoken cache permission issues
os.environ["TIKTOKEN_CACHE_DIR"] = "/tmp/tiktoken_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/transformers_cache"
os.environ["HF_HOME"] = "/tmp/hf_home"
os.environ["XDG_CACHE_HOME"] = "/tmp/xdg_cache"

def validate_api_key(api_key: Optional[str]) -> bool:
    """
    Validate OpenAI API key format.

    Args:
        api_key: The API key to validate

    Returns:
        bool: True if valid, False otherwise
    """
    if not api_key:
        return False
    if not isinstance(api_key, str):
        return False
    # OpenAI keys typically start with 'sk-'
    if not api_key.startswith('sk-'):
        logger.warning("API key does not start with 'sk-' - may be invalid format")
    return True


def get_api_key() -> Optional[str]:
    """
    Retrieve OpenAI API key from Streamlit secrets or environment variables.

    Returns:
        str: The API key if found and valid, None otherwise
    """
    api_key = None

    # Try Streamlit secrets first
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
        logger.info("API key loaded from Streamlit secrets")
    except (KeyError, FileNotFoundError) as e:
        logger.info("API key not found in Streamlit secrets, checking environment variables")
        # Try environment variable
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            logger.info("API key loaded from environment variable")

    if not validate_api_key(api_key):
        logger.error("No valid OpenAI API key found")
        st.error("⚠️ OpenAI API key not found or invalid. Please set it in Streamlit secrets or as OPENAI_API_KEY environment variable.")
        st.stop()

    return api_key


# Get and validate API key
OPENAI_API_KEY = get_api_key()
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Cache the index loading so it only happens once
@st.cache_resource
def load_vector_index() -> Optional[VectorStoreIndex]:
    """
    Load the pre-built LlamaIndex from persistent storage.

    This function loads a vector store index that contains embeddings and document
    chunks from telecom company 10-K filings. The index is cached to avoid
    reloading on every request.

    Returns:
        VectorStoreIndex: The loaded index, or None if loading fails

    Raises:
        Does not raise exceptions; errors are logged and displayed via Streamlit UI
    """
    try:
        logger.info("Attempting to load vector index from storage")

        # Check if index directory exists
        if not os.path.exists(INDEX_STORAGE_DIR):
            error_msg = f"The {INDEX_STORAGE_DIR} directory doesn't exist. Please make sure it's correctly uploaded."
            logger.error(error_msg)
            st.error(f"⚠️ {error_msg}")
            return None

        # Load the index from storage
        storage_context = StorageContext.from_defaults(persist_dir=INDEX_STORAGE_DIR)
        index = load_index_from_storage(storage_context)

        logger.info("Vector index loaded successfully")
        return index

    except FileNotFoundError as e:
        error_msg = f"Index files not found: {str(e)}"
        logger.error(error_msg, exc_info=True)
        st.error(f"⚠️ {error_msg}")
        return None
    except Exception as e:
        error_msg = f"Error loading index: {str(e)}"
        logger.error(error_msg, exc_info=True)
        st.error(f"⚠️ {error_msg}")
        return None

def sanitize_query(query: str) -> str:
    """
    Sanitize user input to prevent injection attacks and ensure valid queries.

    Args:
        query: Raw user input

    Returns:
        str: Sanitized query

    Raises:
        ValueError: If query is empty after sanitization or exceeds maximum length
    """
    if not query:
        raise ValueError("Query cannot be empty")

    # Remove excessive whitespace
    query = ' '.join(query.split())

    # Limit length
    if len(query) > MAX_QUERY_LENGTH:
        logger.warning(f"Query truncated from {len(query)} to {MAX_QUERY_LENGTH} characters")
        query = query[:MAX_QUERY_LENGTH]

    if not query:
        raise ValueError("Query is empty after sanitization")

    return query


def check_rate_limit() -> bool:
    """
    Check if the user has exceeded the rate limit for queries.

    Uses session state to track query timestamps and enforce a limit
    of QUERIES_PER_MINUTE queries per minute.

    Returns:
        bool: True if request is within rate limit, False otherwise
    """
    if 'query_timestamps' not in st.session_state:
        st.session_state.query_timestamps = []

    now = time.time()

    # Remove timestamps older than 60 seconds
    st.session_state.query_timestamps = [
        t for t in st.session_state.query_timestamps
        if now - t < 60
    ]

    # Check if limit exceeded
    if len(st.session_state.query_timestamps) >= QUERIES_PER_MINUTE:
        logger.warning("Rate limit exceeded")
        return False

    # Add current timestamp
    st.session_state.query_timestamps.append(now)
    return True


def query_index(index: Optional[VectorStoreIndex], query_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Query the vector index with natural language and return response with sources.

    Args:
        index: The loaded VectorStoreIndex instance
        query_text: User's natural language question

    Returns:
        Tuple containing:
            - str: The AI-generated response or error message
            - List[Dict]: Source documents with text previews and relevance scores
    """
    if not index:
        logger.error("Attempted query with no loaded index")
        return "❌ Error: Index not loaded properly.", []

    try:
        logger.info(f"Processing query: {query_text[:100]}...")
        start_time = time.time()

        # Create query engine
        query_engine = index.as_query_engine(response_mode="compact")
        response_obj = query_engine.query(query_text)

        # Extract response text
        if hasattr(response_obj, 'response'):
            clean_response = response_obj.response
        else:
            clean_response = str(response_obj)

        # Extract source documents
        sources = []
        if hasattr(response_obj, 'source_nodes'):
            for node in response_obj.source_nodes:
                source_info = {
                    'text': node.text[:300] + "..." if len(node.text) > 300 else node.text,
                    'score': getattr(node, 'score', None)
                }
                sources.append(source_info)

        duration = time.time() - start_time
        logger.info(f"Query completed successfully in {duration:.2f}s")

        return clean_response, sources

    except ImportError as e:
        error_msg = f"Missing required library: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"❌ {error_msg}", []
    except Exception as e:
        error_msg = f"Error processing query: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"❌ {error_msg}", []
    
# Main app function
def main() -> None:
    """
    Main application entry point.

    Orchestrates the Streamlit UI, handles user interactions, and coordinates
    query processing through the vector index.
    """
    logger.info("Application started")

    # App header with logo
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        # Try to load logo, but don't fail if it doesn't exist
        try:
            if os.path.exists(LOGO_PATH):
                st.image(LOGO_PATH, width=150)
            else:
                st.write("📊")  # Fallback emoji if no logo
        except (FileNotFoundError, OSError) as e:
            logger.warning(f"Logo could not be loaded: {str(e)}")
            st.write("📊")  # Fallback emoji if no logo

        st.markdown('<h1 class="main-header">Telecom 10-K Analyzer</h1>', unsafe_allow_html=True)
        st.markdown('<p class="subtitle">Explore and analyze insights from telecom company annual reports</p>', unsafe_allow_html=True)
    
    # Load the index
    with st.spinner("Loading index..."):
        index = load_vector_index()
    
    # Display a warning if the index isn't loaded
    if not index:
        st.warning("⚠️ The index could not be loaded. Please check your setup.")
    
    # Initialize query history in session state
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []

    # Query input section
    st.write("### Ask your question")

    # Example queries as clickable buttons
    st.write("**Quick Examples:**")
    col1, col2, col3 = st.columns(3)
    examples = [
        "What are T-Mobile's main risk factors?",
        "Compare revenue growth across companies",
        "What are Verizon's 5G investments?"
    ]

    for idx, (col, example) in enumerate(zip([col1, col2, col3], examples)):
        with col:
            if st.button(example, key=f"example_{idx}", use_container_width=True):
                st.session_state.current_query = example

    # Query text area
    default_query = st.session_state.get('current_query', '')
    query = st.text_area(
        "Enter your question about telecom 10-K reports:",
        value=default_query,
        height=100,
        placeholder=DEFAULT_QUERY_PLACEHOLDER,
        help="Ask any question about the telecom companies' 10-K filings."
    )

    # Clear the current_query after it's been used
    if 'current_query' in st.session_state:
        del st.session_state.current_query

    # Submit button
    col1, col2, col3 = st.columns([3, 1, 3])
    with col2:
        submit_button = st.button("Submit Query", type="primary", use_container_width=True)

    # Process the query when the button is clicked
    if submit_button:
        if not query:
            st.error("❌ Please enter a query.")
        else:
            # Check rate limit
            if not check_rate_limit():
                st.warning(f"⚠️ Rate limit exceeded. You can make up to {QUERIES_PER_MINUTE} queries per minute. Please wait before submitting more queries.")
            else:
                try:
                    # Sanitize input
                    sanitized_query = sanitize_query(query)

                    with st.spinner("Processing your query..."):
                        # Query the index
                        response, sources = query_index(index, sanitized_query)

                        # Add to query history
                        st.session_state.query_history.append({
                            'query': sanitized_query,
                            'response': response,
                            'timestamp': time.time()
                        })

                        # Display the response
                        st.write("### Response")
                        st.write(response)

                        # Display source documents if available
                        if sources:
                            with st.expander("📚 View Source Documents"):
                                for idx, source in enumerate(sources, 1):
                                    st.write(f"**Source {idx}**")
                                    if source['score'] is not None:
                                        st.write(f"*Relevance Score: {source['score']:.3f}*")
                                    st.write(source['text'])
                                    st.divider()

                except ValueError as e:
                    st.error(f"❌ Invalid query: {str(e)}")
                    logger.warning(f"Invalid query: {str(e)}")
                except Exception as e:
                    st.error(f"❌ An unexpected error occurred: {str(e)}")
                    logger.error(f"Unexpected error in main: {str(e)}", exc_info=True)
    
    # About This Project section
    st.markdown('<h4 class="info-header">About This Project</h4>', unsafe_allow_html=True)


    st.markdown('<h5 class="info-subheader">Purpose</h5>', unsafe_allow_html=True)
    st.write("""
    I wanted to try vectorizing and indexing an LLM from my own subset of information. This can be scaled towards leveraging different bodies of text. A practical implementation may include using Whisper API to transcribe customer service interactions and indexing/vectorizing the conversations for internal customer service analytics.
    """)

    st.markdown('<h5 class="info-subheader">How It Works</h5>', unsafe_allow_html=True)
    st.write("""
    The application uses LlamaIndex to create a searchable knowledge base from the text of telecom companies'
    10-K filings. When you ask a question, the system retrieves the most relevant information from these filings
    and uses OpenAI's language models to generate a human-readable response.
    """)

    st.markdown('<h5 class="info-subheader">Data Sources</h5>', unsafe_allow_html=True)
    st.write("""
    Using the SEC EDGAR API, I pulled information from 10K reports for companies in the Telecom industry.
    This demo includes 10-K filings from major telecom companies including T-Mobile (TMUS), AT&T (T),
    Verizon (VZ), and EchoStar (SATS).
    """)
    
    # Footer
    st.markdown('<div class="footer">Created by Nizar Hoss - © 2025</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()