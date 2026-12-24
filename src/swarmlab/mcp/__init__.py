"""User-facing MCP server prototype for SwarmLab verified-work bounties.

The server hands out scoped leases and accepts untrusted unified diffs. It never
holds upstream credentials and never runs submitted code in its own process.
See ``docs/MCP_PROTOTYPE.md`` for the trust boundary.
"""
