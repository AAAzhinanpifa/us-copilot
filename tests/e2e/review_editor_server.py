"""浏览器端到端验证的服务端夹具：合成数据 + 审查服务（临时目录，不碰真实判定库）。

用法（需要本机 Chrome 和 playwright-core）：
    python tests/e2e/review_editor_server.py 8799 > /tmp/rg_e2e_server.log &
    PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core node tests/e2e/review_editor_e2e.js /tmp/rg_e2e_server.log

服务启动后把 URL、判定库、沙箱路径以一行 JSON 打到 stdout，E2E 脚本据此连接。
全部用 tests/test_review_gallery.py 的合成夹具，不含任何真实影像。
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import test_review_gallery as t  # noqa: E402
import review_gallery as gallery  # noqa: E402


class Case(t._Case):
    def runTest(self):
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8799
    c = Case()
    c.setUp()
    sandbox = Path(c._tmp.name).resolve() / "sandbox"
    server, url = gallery.make_server(c.reports, c.verdicts, c.cache, port, sandbox_root=sandbox)
    print(json.dumps({"url": url, "reports": str(c.reports), "verdicts": str(c.verdicts),
                      "sandbox": str(sandbox),
                      "ids": [it["id"] for it in gallery.collect_items(c.reports)]}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
