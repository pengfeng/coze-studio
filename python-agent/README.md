# LLM Agent - Python ReAct Implementation

A Python implementation of the ReAct (Reasoning + Acting) agent pattern with streaming support, context management, and tool calling capabilities.

## Features

- **ReAct Agent Pattern**: Implements reasoning and acting cycles with LLM
- **Streaming Responses**: Real-time response streaming with multiple output formats
- **Context Management**: Intelligent token counting and conversation truncation
- **Tool Integration**: Extensible tool system with validation and parallel execution
- **Type Safety**: Full type annotations and runtime validation with Pydantic

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd python-agent

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Basic Usage

```python
import asyncio
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState

async def main():
    # Create agent state
    state = AgentState()
    
    # Create and run agent
    runner = AgentRunner()
    
    async for response in runner.stream_execute(
        user_input="What's the weather like today?",
        agent_state=state
    ):
        print(response.content)

if __name__ == "__main__":
    asyncio.run(main())
```

## Project Structure

```
src/llm_agent/
├── core/              # Core agent implementation
├── llm/              # LLM integration and clients
├── streaming/        # Response streaming and formatting
├── context/          # Context window management
├── tools/            # Tool system and validation
├── events/           # Event types and processing
└── utils/            # Utilities and helpers
```

## Configuration

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

Or create a `.env` file:

```
OPENAI_API_KEY=your-api-key-here
OPENAI_MODEL=gpt-4
```

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=llm_agent

# Run specific test file
pytest tests/unit/test_agent_state.py
```

### Code Quality

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Type checking
mypy src/

# Linting
flake8 src/ tests/
```

## Architecture

### Core Components

- **AgentState**: Manages conversation context and message history
- **AgentRunner**: Main execution engine with streaming support
- **ReActAgent**: Implements the ReAct pattern with tool calling
- **MessageProcessor**: Handles event processing and message routing
- **OpenAIClient**: LLM API integration with streaming

### Streaming Support

The agent supports real-time streaming responses with multiple output formats:

- **Markdown**: Rich text formatting
- **JSON**: Structured data output  
- **Plain**: Simple text output

### Context Management

Intelligent context window management:

- Token counting and limits
- Message truncation strategies
- Context compression
- System message preservation

## Examples

See the `examples/` directory for:

- **simple_calculator.py**: Basic calculator agent
- **weather_query.py**: Weather API integration
- **streaming_agent.py**: Real-time streaming demo
- **context_aware_bot.py**: Context management example

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Support

- Documentation: [docs/](docs/)
- Issues: [GitHub Issues](https://github.com/coze-dev/coze-studio/issues)
- Discussions: [GitHub Discussions](https://github.com/coze-dev/coze-studio/discussions)