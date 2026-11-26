# MCP vs Native Function Calling in Production Agents

- **Model Context Protocol (MCP)** decouples tool hosts from tool servers via JSON-RPC 2.0 (stdio or Streamable HTTP). Teams can share one MCP server across IDE copilots, internal chatbots, and CI bots without rewriting glue code.
- **Native Function Calling** minimizes serialization hops and network latency inside tight single-app loops, making it faster when tools live in-process.
- **Trade-offs**: MCP introduces subprocess/network lifecycle management and schema negotiation overhead; Function Calling couples tool schemas tightly to a specific orchestrator runtime.
- **Best Practice**: Use native Function Calling for latency-critical internal primitives (`read_file`, memory lookup) and MCP for cross-team connectors (GitHub, Postgres, Slack, Jira).
