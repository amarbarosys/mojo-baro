#!/usr/bin/env bash
# Scripted MCP server for agentkit tests: newline-delimited JSON-RPC on stdio.
# Tools: echo, env, image, err, slow, noise, kid. Page 1 of tools/list carries nextCursor "c2".
set -u
reply() { printf '%s\n' "$1"; }
esc() { local s=$1; s=${s//\\/\\\\}; s=${s//\"/\\\"}; printf '%s' "$s"; }
while IFS= read -r line; do
  id=$(sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p' <<<"$line")
  case "$line" in
    *'"method":"initialize"'*)
      reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"fake\",\"version\":\"1\"}}}" ;;
    *'"method":"notifications/initialized"'*) : ;;
    *'"method":"tools/list"'*)
      if [[ $line == *'"cursor":"c2"'* ]]; then
        reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"two\",\"description\":\"second page\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}]}}"
      else
        reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"echo\",\"description\":\"echoes\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}}}},{\"name\":\"bare\"}],\"nextCursor\":\"c2\"}}"
      fi ;;
    *'"method":"tools/call"'*)
      name=$(sed -n 's/.*"params":{"name":"\([a-z_]*\)".*/\1/p' <<<"$line")
      args=$(sed -n 's/.*"arguments":\(.*\)}}$/\1/p' <<<"$line")
      case "$name" in
        echo) reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"$(esc "$args")\"}]}}" ;;
        env)
          vn=$(sed -n 's/.*"arguments":{"name":"\([A-Za-z_]*\)".*/\1/p' <<<"$line")
          reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"$vn=${!vn-UNSET}\"}]}}" ;;
        image) reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"shot\"},{\"type\":\"image\",\"data\":\"aGk=\",\"mimeType\":\"image/png\"}]}}" ;;
        err) reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"isError\":true,\"content\":[{\"type\":\"text\",\"text\":\"tool failed\"}]}}" ;;
        slow) sleep 3; reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"late\"}]}}" ;;
        noise)
          reply '{"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info"}}'
          reply '{"jsonrpc":"2.0","id":9999,"result":{"content":[{"type":"text","text":"stale"}]}}'
          reply 'not json at all'
          reply '{"jsonrpc":"2.0","id":"s1","method":"ping"}'
          reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"real\"}]}}" ;;
        kid)
          sleep 300 &
          reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"$!\"}]}}" ;;
        *) reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32602,\"message\":\"unknown tool $name\"}}" ;;
      esac ;;
    *) [ -n "$id" ] && reply "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}" ;;
  esac
done
