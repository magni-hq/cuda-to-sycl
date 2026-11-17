"""Minimal stdio MCP client used by the agent+MCP arm to reach the cu2sycl MCP
server (subagents cannot load MCP servers natively).

    python mcp_call.py list                          # tools/list
    python mcp_call.py <tool> '<json arguments>'     # tools/call, prints the result

Environment (set by the wrapper the agents are given):
    CU2SYCL_MCP_EXE    path to the cu2sycl-mcp executable
    CU2SYCL_MCP_ROOTS  directories the server may read/write (the agent's scratch dir)
    CU2SYCL_SRC        cu2sycl source tree to import (pins the translator version)

`check_compile` is refused: both agent arms compile through the same remote
DPC++ helper under the same invocation limit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

BLOCKED = {"check_compile"}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tool = sys.argv[1]
    if tool in BLOCKED:
        print(f"error: {tool} is not available in this benchmark; use the compile helper instead")
        return 2
    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    env = dict(os.environ)
    if env.get("CU2SYCL_SRC"):
        env["PYTHONPATH"] = env["CU2SYCL_SRC"] + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.Popen([env["CU2SYCL_MCP_EXE"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=env, text=True, encoding="utf-8")

    def send(msg):
        p.stdin.write(json.dumps(msg) + "\n")
        p.stdin.flush()

    def recv(want_id):
        for line in p.stdout:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if m.get("id") == want_id:
                return m
        raise SystemExit("error: server closed the connection")

    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                     "clientInfo": {"name": "agentport-mcp-call", "version": "1"}}})
    init = recv(1)
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    if tool == "list":
        # a native MCP client shows the server's instructions to the model; so does `list`
        # (added for Amendment 2; no agent of the earlier arms ever called `list`)
        instr = init.get("result", {}).get("instructions")
        if instr:
            print("Server instructions: " + instr.strip())
            print()
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        r = recv(2)
        for t in r["result"]["tools"]:
            if t["name"] not in BLOCKED:
                print(f"- {t['name']}: {t.get('description', '').strip()}")
                print("  input schema: " + json.dumps(t.get("inputSchema", {}).get("properties", {})))
    else:
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args}})
        r = recv(2)
        if "error" in r:
            print("error: " + json.dumps(r["error"]))
        else:
            res = r["result"]
            if res.get("structuredContent") is not None:
                print(json.dumps(res["structuredContent"], indent=1))
            else:
                for c in res.get("content", []):
                    print(c.get("text", json.dumps(c)))
            if res.get("isError"):
                print("(tool reported an error)")
    p.stdin.close()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
