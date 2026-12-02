//! baro-agentkit: the pieces baro-serve agent mode is built from.
//! mcp (client), profile (loader), policy (pure guards), toolwire (per-family tool-call parsers).
//! Frozen API: docs/design/agent-lane.md section 5.

pub mod mcp;
pub mod policy;
pub mod profile;
pub mod toolwire;
