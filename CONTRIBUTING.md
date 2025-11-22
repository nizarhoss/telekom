# Contributing to Telecom 10-K Analyzer

Thank you for your interest in contributing to the Telecom 10-K Analyzer! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Code Style](#code-style)
- [Submitting Changes](#submitting-changes)

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment for all contributors.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/your-username/telekom.git
   cd telekom
   ```
3. **Add the upstream repository**:
   ```bash
   git remote add upstream https://github.com/original-owner/telekom.git
   ```

## Development Setup

### Prerequisites

- Python 3.8 or higher
- Git
- OpenAI API key (for testing)

### Installation

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install development dependencies:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

3. Set up your environment variables:
   ```bash
   export OPENAI_API_KEY="sk-your-test-key"
   ```

## Making Changes

### Branch Naming

Create a descriptive branch name:
- `feature/add-xyz` - for new features
- `fix/bug-description` - for bug fixes
- `docs/update-readme` - for documentation changes
- `refactor/improve-xyz` - for code refactoring
- `test/add-xyz-tests` - for adding tests

Example:
```bash
git checkout -b feature/add-export-functionality
```

### Commit Messages

Write clear, descriptive commit messages:

```
Add export functionality for query results

- Implement CSV export
- Implement PDF export
- Add export button to UI
- Update documentation
```

Guidelines:
- Use the imperative mood ("Add feature" not "Added feature")
- First line is a summary (50 chars or less)
- Add a blank line, then detailed description if needed
- Reference issues/PRs when applicable

## Testing

### Running Tests

Run all tests:
```bash
pytest
```

Run with coverage:
```bash
pytest --cov=. --cov-report=term-missing
```

Run specific test file:
```bash
pytest tests/test_app.py
```

Run specific test:
```bash
pytest tests/test_app.py::TestInputValidation::test_sanitize_query_valid_input
```

### Writing Tests

- Write tests for all new functionality
- Maintain or improve code coverage
- Use descriptive test names
- Follow the existing test structure
- Use mocks for external dependencies (OpenAI API, file system, etc.)

Example:
```python
def test_sanitize_query_removes_extra_whitespace():
    """Test that sanitize_query removes excessive whitespace."""
    from streamlit_app import sanitize_query

    query = "What  are   T-Mobile's    risk factors?"
    result = sanitize_query(query)
    assert result == "What are T-Mobile's risk factors?"
```

## Code Style

### Formatting

We use **Black** for code formatting:
```bash
black streamlit_app.py tests/
```

### Linting

We use **Ruff** for linting:
```bash
ruff check .
```

Fix auto-fixable issues:
```bash
ruff check . --fix
```

### Type Checking

We use **MyPy** for type checking:
```bash
mypy streamlit_app.py
```

### Pre-commit Checklist

Before committing, ensure:
- [ ] Code is formatted with Black
- [ ] Code passes Ruff linting
- [ ] All tests pass
- [ ] Type hints are added for new functions
- [ ] Docstrings are added for new functions
- [ ] Coverage hasn't decreased

You can run all checks at once:
```bash
black streamlit_app.py tests/ && \
ruff check . && \
mypy streamlit_app.py && \
pytest --cov=. --cov-report=term-missing
```

## Submitting Changes

### Pull Request Process

1. **Update your branch** with the latest upstream changes:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

3. **Create a Pull Request** on GitHub with:
   - Clear title describing the change
   - Description of what changed and why
   - Reference to any related issues
   - Screenshots for UI changes
   - Test results if applicable

### Pull Request Template

```markdown
## Description
Brief description of the changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Tests pass locally
- [ ] Added new tests for new functionality
- [ ] Coverage maintained or improved

## Checklist
- [ ] Code follows project style guidelines
- [ ] Self-review completed
- [ ] Comments added for complex code
- [ ] Documentation updated
- [ ] No new warnings generated
```

### Review Process

- All PRs require at least one review
- Address reviewer feedback promptly
- Keep PRs focused and reasonably sized
- Update the PR if requirements change

## Documentation

### Code Documentation

- Add docstrings to all functions and classes
- Use Google-style docstrings:

```python
def function_name(param1: str, param2: int) -> bool:
    """
    Brief description of function.

    Longer description if needed, explaining what the function does,
    any important algorithms or side effects.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When param1 is empty
    """
    pass
```

### README Updates

Update README.md when:
- Adding new features
- Changing setup/installation process
- Modifying configuration options
- Adding new dependencies

## Questions?

If you have questions:
1. Check existing issues and PRs
2. Review the README and documentation
3. Open a new issue with the "question" label

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.

---

Thank you for contributing to Telecom 10-K Analyzer! 🎉
