Agent Query Loop Architecture

  The agent query loop in Coze Studio follows this flow:

  1. Entry Point - Agent Run Service

  Location: backend/domain/conversation/agentrun/service/agent_run_impl.go:82

  The main entry point is AgentRun() method which:
  - Creates a runtime dependence context
  - Calls the core run() method in a goroutine
  - Returns a stream reader for real-time responses

  2. Core Execution Flow

  Location: backend/domain/conversation/agentrun/service/agent_run_impl.go:105

  The run() method orchestrates:
  - Agent retrieval: handlerAgent() - Gets agent configuration
  - History loading: handlerHistory() - Loads conversation context
  - Run record creation: createRunRecord() - Creates execution tracking
  - Input processing: handlerInput() - Processes user query
  - Stream execution: handlerStreamExecute() - Main execution loop

  3. Agent Flow Builder

  Location: backend/domain/agent/singleagent/internal/agentflow/agent_flow_builder.go:60

  The BuildAgent() function creates the execution graph using Eino framework:
  - ReAct Agent: Uses react.NewAgent() for tool-calling LLMs (line 174)
  - Graph Construction: Builds execution nodes for:
    - Persona rendering
    - Knowledge retrieval
    - Tool pre-retrieval
    - Prompt template assembly
    - LLM execution
    - Suggestion generation

  4. Plan Generation & Tool Calling

  Location: backend/domain/agent/singleagent/internal/agentflow/callback_reply_chunk.go

  The ReAct agent pattern handles:
  - Function Calls: EventTypeOfFuncCall events trigger tool execution
  - Tool Responses: EventTypeOfToolsMessage events process tool results
  - Context Management: Maintains conversation state through AgentState

  5. Message Processing Loop

  Location: backend/domain/conversation/agentrun/service/agent_run_impl.go:467

  The push() method processes streaming events:
  - Tool Calls: handlerFunctionCall() - Processes LLM tool requests
  - Tool Responses: handlerTooResponse() - Handles tool execution results
  - Model Answers: Streams LLM responses with tool call detection
  - Knowledge: handlerKnowledge() - RAG retrieval results
  - Interrupts: handlerInterrupt() - Manages interactive flows

  Key Components:

  1. LLM Inference: Uses Eino's react.NewAgent with tool-calling models
  2. Tool Management: Plugin, workflow, database, and variable tools
  3. Context Management: AgentState maintains messages and user input
  4. Streaming: Real-time event processing via schema.StreamReader/Writer
  5. Checkpointing: Supports resumable execution for complex workflows

  The system uses CloudWego Eino as the underlying agent framework, implementing a ReAct
  (Reasoning + Acting) pattern where the LLM generates plans through tool calls, executes
  them, and incorporates results back into the conversation context.