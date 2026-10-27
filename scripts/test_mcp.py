"""MCP 内存客户端测试：不启动进程，直接把 server 对象当传输测。

用法：python scripts/test_mcp.py
验证：① 工具能被发现（tools/list）② 工具能被调用（tools/call）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_server"))
sys.path.insert(0, str(ROOT))

import anyio  # noqa: E402
from mcp import Client  # noqa: E402
import server  # noqa: E402


async def main() -> None:
    async with Client(server.mcp) as client:
        tools = await client.list_tools()
        names = [t.name for t in getattr(tools, "tools", tools)]
        print(f"tools/list: {len(names)} 个工具")
        for n in names:
            print("  -", n)

        res = await client.call_tool("list_patients", {})
        print("\ntools/call list_patients →")
        print(" ", res)

        res2 = await client.call_tool(
            "read_report", {"pid": "P002"})
        print("\ntools/call read_report(P002) →")
        print(" ", str(res2)[:300])


if __name__ == "__main__":
    anyio.run(main)
