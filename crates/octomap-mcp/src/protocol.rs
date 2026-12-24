//! MCP over stdio: newline-delimited JSON-RPC 2.0.
//!
//! stdout carries protocol frames only; everything else goes to stderr.

use std::io::{BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use serde_json::{json, Value};

use crate::state::WindowCache;
use crate::{log, tools, Config};

/// Protocol revisions this server speaks; the first is preferred.
pub const PROTOCOL_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

pub struct Server {
    pub cfg: Config,
    pub cache: WindowCache,
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

fn result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

impl Server {
    pub fn new(cfg: Config) -> Self {
        let cache = WindowCache::new(cfg.max_windows);
        Self { cfg, cache }
    }

    /// Handles one incoming line. Returns the response to send, if any.
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Some(error(Value::Null, PARSE_ERROR, format!("parse error: {e}"))),
        };
        let Some(obj) = msg.as_object() else {
            return Some(error(
                Value::Null,
                INVALID_REQUEST,
                "expected a JSON-RPC request object",
            ));
        };
        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            // A response from the client (we never send requests) or garbage.
            return id.map(|id| error(id, INVALID_REQUEST, "missing 'method'"));
        };
        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        let Some(id) = id else {
            // Notification: nothing to answer (initialized, cancelled, ...).
            return None;
        };
        Some(self.handle_request(id, method, &params))
    }

    fn handle_request(&mut self, id: Value, method: &str, params: &Value) -> Value {
        match method {
            "initialize" => {
                let requested = params.get("protocolVersion").and_then(Value::as_str);
                let version = requested
                    .filter(|v| PROTOCOL_VERSIONS.contains(v))
                    .unwrap_or(PROTOCOL_VERSIONS[0]);
                let client = params
                    .pointer("/clientInfo/name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown client");
                log(&format!("initialize from {client} (protocol {version})"));
                result(
                    id,
                    json!({
                        "protocolVersion": version,
                        "capabilities": {"tools": {"listChanged": false}},
                        "serverInfo": {
                            "name": "octomap-mcp",
                            "title": "octomap-mcp: 3D spatial debugging for ROS 2 recordings",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "instructions": tools::INSTRUCTIONS,
                    }),
                )
            }
            "ping" => result(id, json!({})),
            "tools/list" => result(id, tools::list()),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return error(id, INVALID_PARAMS, "tools/call needs params.name");
                };
                if !tools::is_known(name) {
                    return error(id, INVALID_PARAMS, format!("unknown tool '{name}'"));
                }
                let args = params.get("arguments").cloned().unwrap_or(Value::Null);
                let t0 = Instant::now();
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    tools::call(name, &args, &self.cfg, &mut self.cache)
                }));
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let body = match outcome {
                    Ok(Ok(v)) => {
                        log(&format!("{name} ok in {ms:.1} ms"));
                        json!({
                            "content": [{"type": "text", "text": v.to_string()}],
                            "structuredContent": v,
                            "isError": false,
                        })
                    }
                    Ok(Err(e)) => {
                        log(&format!("{name} error in {ms:.1} ms: {}", e.0));
                        json!({"content": [{"type": "text", "text": e.0}], "isError": true})
                    }
                    Err(_) => {
                        log(&format!("{name} panicked"));
                        json!({
                            "content": [{"type": "text", "text": format!("internal error while running {name}; the server is still running (details on its stderr)")}],
                            "isError": true,
                        })
                    }
                };
                result(id, body)
            }
            "resources/list" => result(id, json!({"resources": []})),
            "resources/templates/list" => result(id, json!({"resourceTemplates": []})),
            "prompts/list" => result(id, json!({"prompts": []})),
            other => error(id, METHOD_NOT_FOUND, format!("method not found: {other}")),
        }
    }

    /// Serves until `input` closes.
    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
        for line in input.lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_line(line) {
                let mut s = serde_json::to_string(&resp).unwrap_or_else(|_| {
                    r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"serialization failed"}}"#.into()
                });
                s.push('\n');
                output.write_all(s.as_bytes())?;
                output.flush()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> Server {
        Server::new(Config::default())
    }

    #[test]
    fn handshake_and_errors() {
        let mut s = server();
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#)
            .unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}"#)
            .unwrap();
        assert_eq!(r["result"]["protocolVersion"], PROTOCOL_VERSIONS[0]);
        assert!(s
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
        let r = s.handle_line("{nope").unwrap();
        assert_eq!(r["error"]["code"], PARSE_ERROR);
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":"x","method":"bogus"}"#)
            .unwrap();
        assert_eq!(r["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(r["id"], "x");
        let r = s
            .handle_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nope"}}"#,
            )
            .unwrap();
        assert_eq!(r["error"]["code"], INVALID_PARAMS);
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#)
            .unwrap();
        assert_eq!(r["result"]["tools"].as_array().unwrap().len(), 7);
    }

    #[test]
    fn tool_errors_are_results() {
        let mut s = server();
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"inspect_mcap","arguments":{"bag_path":"/does/not/exist.mcap"}}}"#)
            .unwrap();
        assert_eq!(r["result"]["isError"], true);
        let t = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(t.contains("does not exist"), "{t}");
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"raycast_clearance","arguments":{"window_id":"w_9","origin":[0,0,0],"direction":[1,0,0]}}}"#)
            .unwrap();
        assert_eq!(r["result"]["isError"], true);
        let r = s
            .handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"inspect_mcap","arguments":{"bag_path":"/etc/hosts"}}}"#)
            .unwrap();
        assert!(r["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains(".mcap"));
    }
}
