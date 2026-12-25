# Simple Web Server Example

This directory contains [`server.plang`](./server.plang), a stateful JSON REST API written in the v0.1 English DSL and executed by the prefix AST bytecode VM (`#49`–`#55` HTTP intrinsics).

## What It Demonstrates

- Declarative HTTP routes (`get`, `post`, `put`, `del`) lowered into `#49`–`#52` calls with hoisted `T:id` validator schemas
- Automatic `400` / `422` rejection on invalid typed path params (`:id:int`) or missing/mismatched JSON body fields (`{name: str}`, `{done: bool}`) before entering route handlers
- Collection pipelines (`items | find it.id == id`, `store.items | keep it.id != id`)
- Shorthand records (`{id: store.next_id name done: false}`), optional chaining (`req.json?.name`), null coalescing (`??`), and compound field mutation (`store.next_id += 1`)

## Inspect the Compiled Bytecode & Grammar Masks

```bash
# Disassemble the prefix AST bytecode and sidecar tables
cargo run -- compile examples/web-server/server.plang

# Compile to compact binary PLBC bytecode
cargo run -- compile examples/web-server/server.plang -o /tmp/server.plbc
cargo run -- disasm /tmp/server.plbc

# Trace the 520-byte constrained-decoding BitSet mask at every token
cargo run -- trace-mask examples/web-server/server.plang
```

## Run the Server (Tier 2 VM or Tier 3 AOT Native)

```bash
# Tier 2 VM (defaults to 127.0.0.1:8080; override with PORT)
PORT=8080 cargo run --release -- run examples/web-server/server.plang

# Tier 3 AOT: compile to a standalone native binary
cargo run --release -- build examples/web-server/server.plang -o /tmp/web_server
PORT=8080 /tmp/web_server
```

## Example Requests

```bash
# Health check
curl -s http://127.0.0.1:8080/health

# Create an item (201 Created)
curl -s -X POST http://127.0.0.1:8080/items \
  -H 'Content-Type: application/json' \
  -d '{"name":"build compiler"}'

# Schema validation error (422 Unprocessable Entity — missing `name`)
curl -s -i -X POST http://127.0.0.1:8080/items \
  -H 'Content-Type: application/json' \
  -d '{}'

# List items (200 OK)
curl -s http://127.0.0.1:8080/items

# Fetch item by typed `:id:int` param (200 OK; non-int returns 400 Bad Request)
curl -s http://127.0.0.1:8080/items/1
curl -s -i http://127.0.0.1:8080/items/not-an-int

# Mark item done (200 OK)
curl -s -X PUT http://127.0.0.1:8080/items/1 \
  -H 'Content-Type: application/json' \
  -d '{"done":true}'

# Delete item (200 OK)
curl -s -X DELETE http://127.0.0.1:8080/items/1
```
