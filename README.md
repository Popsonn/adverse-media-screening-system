# 🔍 Production-Ready Multi-Agent Adverse Media Screening System

> **AAIDC Module 3 Project** - Enterprise-grade FATF-compliant adverse media screening powered by AI agents

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Test Coverage](https://img.shields.io/badge/coverage-85%25-brightgreen.svg)](tests/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io)

A production-ready multi-agent system that automates adverse media screening for KYC/AML compliance. Four specialized AI agents work together to identify entities, search for relevant articles, classify them against FATF taxonomy, and resolve conflicts—delivering accurate, auditable results in 45-90 seconds.

📄 **[Read the Full Technical Publication →](https://app.readytensor.ai/publications/production-ready-multi-agent-adverse-media-screening-system-IjNOk19KlIYH)**

---

## 🎯 What Problem Does This Solve?

Financial institutions must continuously screen entities (individuals and organizations) for adverse media coverage as part of Know Your Customer (KYC) and Anti-Money Laundering (AML) compliance. Traditional approaches fail:

- **Manual screening**: Slow, inconsistent, doesn't scale
- **Simple keyword matching**: Too many false positives, misses context
- **Entity disambiguation**: Can't distinguish between people with similar names

This system solves these challenges through intelligent agent coordination, comprehensive testing, security guardrails, and a production-ready interface.

---

## ✨ Key Features

### 🤖 **Multi-Agent Architecture**
- **Entity Disambiguation Agent**: Resolves identity using search, NER, and semantic matching
- **Search Quality Agent**: Finds relevant adverse media through progressive search strategies
- **Classification Agent**: Dual-LLM validation categorizes articles across 6 FATF categories
- **Conflict Resolution Agent**: Handles disagreements through rule-based logic and LLM arbitration

### 🧪 **Comprehensive Testing** (100+ Tests)
- Unit tests (36 tests) - Individual agent behavior validation
- Integration tests (8 tests) - Multi-agent collaboration
- System tests (4 tests) - End-to-end workflows
- Security tests (18 tests) - Prompt injection, XSS, input validation
- **85% overall code coverage** | 95% guardrails coverage

### 🛡️ **Production Security Guardrails**
- **Input Validation**: Blocks prompt injection (15+ OWASP patterns), XSS attacks
- **Output Validation**: Logical consistency checks, evidence quality assessment
- **Bias Detection**: Evidence-aware scoring prevents discriminatory patterns
- **Rate Limiting**: Smart throttling for Groq, Together AI, Brave, Tavily APIs

### 💻 **Production-Grade UI**
- Built with **Streamlit** for compliance analyst workflows
- Progressive disclosure input forms with optional context fields
- Status-based rendering (Clean, Adverse, Needs Context, Manual Review)
- Multi-format exports (JSON, CSV, Summary) with audit trails
- WCAG AA accessibility compliant

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- API keys for: [Groq](https://groq.com), [Brave Search](https://brave.com/search/api/), [Tavily](https://tavily.com), [Together AI](https://together.ai)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Popsonn/adverse-media-screening-system.git
cd adverse-media-screening
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure environment variables**
```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:
```env
GROQ_API_KEY=your_groq_key_here
BRAVE_API_KEY=your_brave_key_here
TAVILY_API_KEY=your_tavily_key_here
TOGETHER_API_KEY=your_together_key_here
```

4. **Run the application**
```bash
streamlit run app.py
```

The UI will open at `http://localhost:8501`

---

## 📊 System Architecture

```
┌─────────────────────┐
│   Entity Input      │
│  (Name + Context)   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐      ┌──────────────────┐
│ Entity              │      │  Input           │
│ Disambiguation      │◄─────┤  Validation      │
│ Agent               │      │  (Guardrails)    │
└──────────┬──────────┘      └──────────────────┘
           │
           ▼
┌─────────────────────┐      ┌──────────────────┐
│ Search Quality      │      │  Rate            │
│ Agent               │◄─────┤  Limiting        │
└──────────┬──────────┘      └──────────────────┘
           │
           ▼
┌─────────────────────┐      ┌──────────────────┐
│ Classification      │      │  Output          │
│ Agent (Dual-LLM)    │─────►│  Validation      │
└──────────┬──────────┘      └──────────────────┘
           │
           ▼
┌─────────────────────┐      ┌──────────────────┐
│ Conflict            │      │  Bias            │
│ Resolution Agent    │─────►│  Detection       │
└──────────┬──────────┘      └──────────────────┘
           │
           ▼
┌─────────────────────┐
│  Final Results      │
│ (CLEAN/COMPLETED/   │
│  NEEDS_CONTEXT/     │
│  MANUAL_REVIEW)     │
└─────────────────────┘
```

---

## 📸 Screenshots

### Entity Input Interface
![Input Form](docs/images/input_form.png)
*Progressive disclosure form with expandable context fields*

### Clean Entity Results
![Clean Results](docs/images/clean_results.png)
*Risk assessment showing no adverse media found*

### High-Risk Entity Results
![Adverse Results](docs/images/adverse_results.png)
*Article classification table with FATF categories and confidence scores*

### Export Options
![Export Options](docs/images/export_options.png)
*Multi-format exports with FATF category breakdown*

---

## 🧪 Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=. --cov-report=html

# Run specific test categories
pytest tests/test_agents/          # Agent tests
pytest tests/test_guardrails/      # Security tests
pytest tests/test_integration/     # Integration tests
pytest tests/test_system/          # End-to-end tests

# Verbose output
pytest -v --tb=short
```

**Test Coverage:**
- Overall: 85%
- Core workflow: 92%
- Agent implementations: 88%
- Guardrails: 95%
- Service integrations: 78%

### Testing Philosophy

My approach reflects three principles for compliance software:

1. **Test reality, not theory**: I use realistic entity names creating disambiguation challenges, actual adverse media patterns from real investigations, and documented attack vectors from security research.
2. **Fail fast, fail clearly**: Test failures immediately indicate what broke and where, dramatically reducing debugging time.
3. **Trust but verify**: Even obviously correct code gets tested. Confidence calculations, date parsing, and string sanitization all have tests because production systems have no room for assumptions.

---

## 📋 Usage Examples

### Basic Screening (Name Only)
```python
from adverse_media_system import AdverseMediaSystem

system = AdverseMediaSystem()
result = system.process_entity(
    entity_name="John Smith"
)
```

### Advanced Screening (With Context)
```python
result = system.process_entity(
    entity_name="John Smith",
    entity_context="CEO of TechCorp, based in San Francisco",
    date_of_birth="1975-03-15",
    occupation="Technology Executive",
    location="San Francisco, CA"
)
```

### Result Structure
```python
{
    "status": "COMPLETED",  # CLEAN | COMPLETED | NEEDS_CONTEXT | MANUAL_REVIEW
    "risk_level": "HIGH",   # CLEAN | LOW | MEDIUM | HIGH
    "entity_name": "John Smith",
    "classifications": [
        {
            "article_title": "...",
            "involvement": "perpetrator",
            "category": "Fraud & Financial Crime",
            "confidence_score": 0.92,
            "reasoning": "...",
            "source_url": "..."
        }
    ],
    "total_articles": 5,
    "adverse_count": 3,
    "processing_time": 67.3
}
```

---

## 🛡️ Security Features

### Prompt Injection Protection
Blocks 15+ documented attack patterns including:
- Instruction override attempts
- System prompt extraction
- Unicode-based obfuscation
- Template injection

### Input Validation
- International names with Unicode support
- XSS prevention (script tags, event handlers blocked)
- Length limits prevent resource exhaustion
- Control character filtering

### Bias Detection
- Evidence-aware scoring (4-dimension analysis)
- Name-pattern databases (Nigerian/African, Arabic/Middle Eastern)
- Severity-based escalation (weak evidence = mandatory review)
- Statistical monitoring for discriminatory patterns

---

## 📖 FATF Taxonomy Categories

The system classifies adverse media across six FATF-defined categories:

1. **Fraud & Financial Crime**: Money laundering, fraud, tax evasion
2. **Corruption & Bribery**: Political corruption, bribery schemes
3. **Organized Crime**: Drug trafficking, arms smuggling
4. **Terrorism & Extremism**: Terrorist financing, extremist activities
5. **Sanctions Evasion**: Violating international sanctions
6. **Other Serious Crimes**: Human trafficking, environmental crimes

---

## 🔧 Configuration

### API Rate Limits (Default)
```python
GROQ: 30 requests/min, 100K tokens/min
TOGETHER_AI: 60 requests/min
BRAVE_SEARCH: 1 request/sec, 2K monthly
TAVILY: 1K requests/month
```

---

## 📚 Documentation

- **[Module 3 - Production Implementation](https://app.readytensor.ai/publications/production-ready-multi-agent-adverse-media-screening-system-IjNOk19KlIYH)** - Testing, Security Guardrails, and User Interface
- **[Module 2 - Agent Architecture](https://app.readytensor.ai/publications/multi-agent-adverse-media-screening-system-GR0KE7L8SCMC)** - Core agent design, workflows, and methodology

---

## 🐛 Known Limitations

1. **Search Quality**: Results depend on publicly available sources via Brave/Tavily APIs
2. **Language Support**: Optimized for English-language adverse media
3. **Historical Coverage**: Limited to articles indexed by search providers
4. **API Costs**: Free-tier limits require rate limiting (upgradable for production)
5. **Processing Time**: 45-90 seconds per entity (dependent on search result volume)

---

## 🤝 Contributing

Contributions welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Write tests for new functionality (maintain 80%+ coverage)
4. Ensure all tests pass (`pytest`)
5. Run security checks (`bandit -r .`)
6. Commit changes (`git commit -m 'Add AmazingFeature'`)
7. Push to branch (`git push origin feature/AmazingFeature`)
8. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **FATF** for adverse media taxonomy standards
- **OWASP** for AI security guidance
- **Ready Tensor** for AAIDC Module 3 curriculum
- **DSPy Framework** for agent orchestration
- **LangGraph** for workflow management

---

## 📬 Contact & Support

- **Publication**: [Read the Technical Documentation](https://app.readytensor.ai/publications/production-ready-multi-agent-adverse-media-screening-system-IjNOk19KlIYH)
- **Issues**: [GitHub Issues](https://github.com/Popsonn/adverse-media-screening-system/issues)
- **Questions**: [Discussions](https://github.com/Popsonn/adverse-media-screening_system/discussions)

---

## 🎓 Course Information

This project was developed as part of the **Agentic AI Developer Certificate (AAIDC) - Module 3** program focused on building production-ready AI systems with comprehensive testing, security guardrails, and user interfaces.

**Tags**: `AAIDC-M3` `Multi-Agent-Systems` `adverse-media-screening` `agentic-AI` `FATF-Compliance` `financial-compliance` `production-AI` `AI-safety`

---

**⭐ If you find this project useful, please consider giving it a star!**