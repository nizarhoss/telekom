"""
Unit tests for the Telecom 10-K Analyzer application.

Tests cover input validation, sanitization, rate limiting, error handling,
and core functionality.
"""

import pytest
import os
import time
from unittest.mock import Mock, patch, MagicMock
from typing import Optional

# Import functions from the main app
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestInputValidation:
    """Test suite for input validation and sanitization."""

    def test_sanitize_query_valid_input(self):
        """Test sanitize_query with valid input."""
        from streamlit_app import sanitize_query

        query = "What are T-Mobile's risk factors?"
        result = sanitize_query(query)
        assert result == query

    def test_sanitize_query_removes_extra_whitespace(self):
        """Test that sanitize_query removes excessive whitespace."""
        from streamlit_app import sanitize_query

        query = "What  are   T-Mobile's    risk factors?"
        result = sanitize_query(query)
        assert result == "What are T-Mobile's risk factors?"

    def test_sanitize_query_truncates_long_queries(self):
        """Test that sanitize_query truncates queries exceeding max length."""
        from streamlit_app import sanitize_query, MAX_QUERY_LENGTH

        long_query = "a" * (MAX_QUERY_LENGTH + 100)
        result = sanitize_query(long_query)
        assert len(result) == MAX_QUERY_LENGTH

    def test_sanitize_query_empty_string(self):
        """Test that sanitize_query raises ValueError for empty string."""
        from streamlit_app import sanitize_query

        with pytest.raises(ValueError, match="Query cannot be empty"):
            sanitize_query("")

    def test_sanitize_query_whitespace_only(self):
        """Test that sanitize_query raises ValueError for whitespace-only input."""
        from streamlit_app import sanitize_query

        with pytest.raises(ValueError, match="Query is empty after sanitization"):
            sanitize_query("   \n\t   ")


class TestAPIKeyValidation:
    """Test suite for API key validation."""

    def test_validate_api_key_valid(self):
        """Test validate_api_key with valid API key."""
        from streamlit_app import validate_api_key

        assert validate_api_key("sk-test123456789") is True

    def test_validate_api_key_none(self):
        """Test validate_api_key with None."""
        from streamlit_app import validate_api_key

        assert validate_api_key(None) is False

    def test_validate_api_key_empty_string(self):
        """Test validate_api_key with empty string."""
        from streamlit_app import validate_api_key

        assert validate_api_key("") is False

    def test_validate_api_key_non_string(self):
        """Test validate_api_key with non-string input."""
        from streamlit_app import validate_api_key

        assert validate_api_key(12345) is False
        assert validate_api_key([]) is False


class TestRateLimiting:
    """Test suite for rate limiting functionality."""

    @patch('streamlit_app.st')
    def test_check_rate_limit_first_query(self, mock_st):
        """Test that first query passes rate limit."""
        from streamlit_app import check_rate_limit

        # Mock session state
        mock_st.session_state = {}

        result = check_rate_limit()
        assert result is True
        assert len(mock_st.session_state['query_timestamps']) == 1

    @patch('streamlit_app.st')
    def test_check_rate_limit_within_limit(self, mock_st):
        """Test queries within rate limit."""
        from streamlit_app import check_rate_limit, QUERIES_PER_MINUTE

        # Mock session state with some queries
        current_time = time.time()
        mock_st.session_state = {
            'query_timestamps': [current_time - 30]  # One query 30 seconds ago
        }

        result = check_rate_limit()
        assert result is True
        assert len(mock_st.session_state['query_timestamps']) == 2

    @patch('streamlit_app.st')
    def test_check_rate_limit_exceeded(self, mock_st):
        """Test that rate limit is enforced."""
        from streamlit_app import check_rate_limit, QUERIES_PER_MINUTE

        # Mock session state with max queries
        current_time = time.time()
        mock_st.session_state = {
            'query_timestamps': [current_time - i for i in range(QUERIES_PER_MINUTE)]
        }

        result = check_rate_limit()
        assert result is False

    @patch('streamlit_app.st')
    def test_check_rate_limit_old_timestamps_removed(self, mock_st):
        """Test that old timestamps are removed from tracking."""
        from streamlit_app import check_rate_limit

        # Mock session state with old timestamps
        current_time = time.time()
        mock_st.session_state = {
            'query_timestamps': [current_time - 120]  # 2 minutes ago
        }

        result = check_rate_limit()
        assert result is True
        # Old timestamp should be removed, new one added
        assert len(mock_st.session_state['query_timestamps']) == 1
        assert mock_st.session_state['query_timestamps'][0] > current_time - 1


class TestQueryIndex:
    """Test suite for query_index function."""

    def test_query_index_with_none_index(self):
        """Test that query_index handles None index gracefully."""
        from streamlit_app import query_index

        response, sources = query_index(None, "test query")
        assert "Error" in response
        assert sources == []

    @patch('streamlit_app.logger')
    def test_query_index_logs_errors(self, mock_logger):
        """Test that query_index logs errors."""
        from streamlit_app import query_index

        response, sources = query_index(None, "test query")
        mock_logger.error.assert_called()

    def test_query_index_with_exception(self):
        """Test that query_index handles exceptions gracefully."""
        from streamlit_app import query_index

        mock_index = Mock()
        mock_index.as_query_engine.side_effect = Exception("API Error")

        response, sources = query_index(mock_index, "test query")
        assert "Error processing query" in response
        assert sources == []

    def test_query_index_successful_query(self):
        """Test successful query execution."""
        from streamlit_app import query_index

        # Create mock index and response
        mock_index = Mock()
        mock_query_engine = Mock()
        mock_response = Mock()
        mock_response.response = "This is the answer"
        mock_response.source_nodes = []

        mock_index.as_query_engine.return_value = mock_query_engine
        mock_query_engine.query.return_value = mock_response

        response, sources = query_index(mock_index, "test query")
        assert response == "This is the answer"
        assert sources == []

    def test_query_index_with_source_nodes(self):
        """Test query with source nodes."""
        from streamlit_app import query_index

        # Create mock with source nodes
        mock_index = Mock()
        mock_query_engine = Mock()
        mock_response = Mock()
        mock_response.response = "This is the answer"

        # Create mock source node
        mock_node = Mock()
        mock_node.text = "This is source text"
        mock_node.score = 0.95
        mock_response.source_nodes = [mock_node]

        mock_index.as_query_engine.return_value = mock_query_engine
        mock_query_engine.query.return_value = mock_response

        response, sources = query_index(mock_index, "test query")
        assert response == "This is the answer"
        assert len(sources) == 1
        assert sources[0]['score'] == 0.95
        assert "This is source text" in sources[0]['text']


class TestLoadVectorIndex:
    """Test suite for load_vector_index function."""

    @patch('streamlit_app.os.path.exists')
    @patch('streamlit_app.st')
    def test_load_vector_index_missing_directory(self, mock_st, mock_exists):
        """Test load_vector_index when directory doesn't exist."""
        from streamlit_app import load_vector_index

        mock_exists.return_value = False

        result = load_vector_index()
        assert result is None
        mock_st.error.assert_called()

    @patch('streamlit_app.os.path.exists')
    @patch('streamlit_app.StorageContext')
    @patch('streamlit_app.load_index_from_storage')
    @patch('streamlit_app.st')
    def test_load_vector_index_success(self, mock_st, mock_load, mock_storage, mock_exists):
        """Test successful index loading."""
        from streamlit_app import load_vector_index

        mock_exists.return_value = True
        mock_index = Mock()
        mock_load.return_value = mock_index

        result = load_vector_index()
        assert result is not None
        mock_load.assert_called_once()

    @patch('streamlit_app.os.path.exists')
    @patch('streamlit_app.StorageContext')
    @patch('streamlit_app.st')
    def test_load_vector_index_file_not_found(self, mock_st, mock_storage, mock_exists):
        """Test load_vector_index with missing files."""
        from streamlit_app import load_vector_index

        mock_exists.return_value = True
        mock_storage.from_defaults.side_effect = FileNotFoundError("Index file not found")

        result = load_vector_index()
        assert result is None
        mock_st.error.assert_called()


class TestGetAPIKey:
    """Test suite for get_api_key function."""

    @patch('streamlit_app.st')
    @patch('streamlit_app.os.environ.get')
    def test_get_api_key_from_secrets(self, mock_env_get, mock_st):
        """Test getting API key from Streamlit secrets."""
        from streamlit_app import get_api_key

        mock_st.secrets = {"OPENAI_API_KEY": "sk-test123"}
        mock_st.stop = Mock()

        result = get_api_key()
        assert result == "sk-test123"

    @patch('streamlit_app.st')
    @patch('streamlit_app.os.environ.get')
    def test_get_api_key_from_environment(self, mock_env_get, mock_st):
        """Test getting API key from environment variable."""
        from streamlit_app import get_api_key

        # Secrets will raise KeyError
        mock_st.secrets.__getitem__.side_effect = KeyError("OPENAI_API_KEY")
        mock_env_get.return_value = "sk-env-key"
        mock_st.stop = Mock()

        result = get_api_key()
        assert result == "sk-env-key"

    @patch('streamlit_app.st')
    @patch('streamlit_app.os.environ.get')
    def test_get_api_key_not_found(self, mock_env_get, mock_st):
        """Test when API key is not found anywhere."""
        from streamlit_app import get_api_key

        # Secrets will raise KeyError
        mock_st.secrets.__getitem__.side_effect = KeyError("OPENAI_API_KEY")
        mock_env_get.return_value = None
        mock_st.stop = Mock()
        mock_st.error = Mock()

        with pytest.raises(AttributeError):
            # Will raise when trying to return None (because st.stop() is mocked)
            result = get_api_key()


class TestConstants:
    """Test that constants are properly defined."""

    def test_constants_exist(self):
        """Test that all required constants exist."""
        from streamlit_app import (
            INDEX_STORAGE_DIR,
            LOGO_PATH,
            MAX_QUERY_LENGTH,
            QUERIES_PER_MINUTE,
            DEFAULT_QUERY_PLACEHOLDER
        )

        assert isinstance(INDEX_STORAGE_DIR, str)
        assert isinstance(LOGO_PATH, str)
        assert isinstance(MAX_QUERY_LENGTH, int)
        assert isinstance(QUERIES_PER_MINUTE, int)
        assert isinstance(DEFAULT_QUERY_PLACEHOLDER, str)

    def test_constants_reasonable_values(self):
        """Test that constants have reasonable values."""
        from streamlit_app import MAX_QUERY_LENGTH, QUERIES_PER_MINUTE

        assert MAX_QUERY_LENGTH > 0
        assert QUERIES_PER_MINUTE > 0
        assert MAX_QUERY_LENGTH <= 10000  # Not too large
        assert QUERIES_PER_MINUTE <= 100  # Not too permissive


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
