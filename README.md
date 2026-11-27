# ORAH

Open harness that lets LLM agents control an SO-101 robot arm. Work in progress.

## Use with Claude Code

Start `orahd`, then register ORAH's tools with any MCP client:

    claude mcp add orah -- orah mcp

The client gets the same tools as ORAH's own loop, plus `start_run` and `end_run`.
