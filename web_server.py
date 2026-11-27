"""Local Web UI Server for Industrial Electrical Manual RAG & Shift-Log AI Agent.

Run:
    python web_server.py
Then open http://127.0.0.1:8080 in your browser.
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

from llm_client import LLMClient
from manual_rag import ManualRAG
from shiftlog_to_excel import extract_records_with_llm, export_records_to_excel

RAG_ENGINE = ManualRAG(manuals_dir="manuals")
RAG_ENGINE.load_manuals()

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<title>工业电气手册 RAG 与交接班台账 AI 助手</title>
<style>
  body { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; background:#f8fafc; color:#0f172a; margin:0; }
  header { background:#111827; color:#fff; padding:16px 24px; border-bottom:3px solid #991b1b; }
  header h1 { margin:0; font-size:18px; }
  header p { margin:4px 0 0; font-size:12px; color:#9ca3af; }
  main { max-width:1100px; margin:20px auto; padding:0 16px; display:grid; gap:16px; }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 10px; font-size:15px; color:#991b1b; }
  .grid3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; }
  label { display:block; font-size:12px; color:#475569; margin-bottom:4px; }
  input, textarea, select { width:100%; box-sizing:border-box; padding:8px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:13px; }
  button { background:#991b1b; color:#fff; border:none; padding:9px 16px; border-radius:6px; font-size:13px; font-weight:600; cursor:pointer; }
  button:hover { background:#7f1d1d; }
  pre { background:#f1f5f9; padding:12px; border-radius:6px; white-space:pre-wrap; font-size:13px; line-height:1.5; border:1px solid #e2e8f0; }
  .muted { font-size:12px; color:#64748b; }
  .cite { background:#fff7ed; border-left:3px solid #c2410c; padding:8px 10px; margin-top:8px; font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>工业电气手册 RAG 问答 &amp; 交接班记录 AI 结构化台账系统</h1>
  <p>真实接入 DeepSeek / 通义千问 / 本地 Ollama 大模型 API · 面向压铸车间电气运维真实提效场景</p>
</header>
<main>
  <div class="card">
    <h2>1. 大模型 API 配置（支持公网 API 或工厂内网 Ollama 私有化部署）</h2>
    <div class="grid3">
      <div>
        <label>API Base URL</label>
        <input id="baseUrl" value="https://api.deepseek.com/v1">
      </div>
      <div>
        <label>Model 名称</label>
        <input id="model" value="deepseek-chat">
      </div>
      <div>
        <label>API Key（本地 Ollama 填 ollama）</label>
        <input id="apiKey" type="password" placeholder="sk-...">
      </div>
    </div>
  </div>

  <div class="card">
    <h2>2. 场景一：英文/中文设备 PDF 手册 RAG 智能检索问答（带原文页码溯源）</h2>
    <p class="muted">将真实压铸机、PLC 或机器人 PDF 说明书放入项目 <code>manuals/</code> 目录即可自动解析索引。</p>
    <div style="display:flex; gap:8px; margin:8px 0;">
      <input id="ragQuery" value="ALM-308 proportional valve 24V coil open circuit check">
      <button onclick="runRag()">检索手册并调用 AI 解答</button>
    </div>
    <pre id="ragOut">等待查询...</pre>
    <div id="ragCites"></div>
  </div>

  <div class="card">
    <h2>3. 场景二：杂乱现场交接班/维保文本 → AI 结构化抽取并导出标准 Excel 台账 (.xlsx)</h2>
    <textarea id="rawLogs" rows="5">2026-11-27 早班：3号压铸机合模安全光幕误报停机25分钟，清理油雾并紧固X10:11/12端子后恢复，领用SICK C4000备用光幕1套，备件库剩余1套。
2026-11-27 中班：2号取件机器人ABB抓手夹紧信号丢失停机35分钟，查到J6轴拖链内SMC D-M9B磁开断线，在RIO-02:DI0.4端子换新验证正常，领用D-M9B 1个，库里还剩2个。
2026-11-27 晚班：1号压铸机压射比例阀无动作停机40分钟，测X32:01线圈开路，更换Rexroth 4WRPEH6线圈1个，剩余库存5个。</textarea>
    <div style="margin-top:8px; display:flex; gap:10px; align-items:center;">
      <button onclick="runExtract()">调用 AI 结构化抽取并生成 Excel</button>
      <a id="dlLink" href="/api/download_excel" style="display:none; font-size:13px; color:#991b1b; font-weight:700;">下载生成的 maintenance_ledger.xlsx</a>
    </div>
    <pre id="extractOut" style="margin-top:10px;">等待解析...</pre>
  </div>
</main>
<script>
function cfg() {
  return {
    base_url: document.getElementById('baseUrl').value.trim(),
    model: document.getElementById('model').value.trim(),
    api_key: document.getElementById('apiKey').value.trim()
  };
}
async function runRag() {
  const out = document.getElementById('ragOut');
  out.textContent = '正在检索 PDF 手册并调用大模型分析...';
  const res = await fetch('/api/rag', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({...cfg(), query: document.getElementById('ragQuery').value})
  });
  const data = await res.json();
  if (data.error) { out.textContent = '错误：' + data.error; return; }
  out.textContent = data.answer;
  document.getElementById('ragCites').innerHTML = (data.citations || []).map(c =>
    `<div class="cite"><strong>来源：${c.source} 第 ${c.page} 页（BM25=${c.score}）</strong><br>${c.text.slice(0,260)}...</div>`
  ).join('');
}
async function runExtract() {
  const out = document.getElementById('extractOut');
  out.textContent = '正在调用大模型进行 JSON 结构化抽取并生成 Excel...';
  const res = await fetch('/api/extract', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({...cfg(), raw_text: document.getElementById('rawLogs').value})
  });
  const data = await res.json();
  if (data.error) { out.textContent = '错误：' + data.error; return; }
  out.textContent = JSON.stringify(data.records, null, 2);
  document.getElementById('dlLink').style.display = 'inline';
}
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/download_excel":
            fpath = os.path.join("output", "maintenance_ledger.xlsx")
            if not os.path.isfile(fpath):
                self._send_json({"error": "尚未生成 Excel 文件"}, 404)
                return
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            self.send_header("Content-Disposition", 'attachment; filename="maintenance_ledger.xlsx"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        client = LLMClient(
            base_url=payload.get("base_url"),
            api_key=payload.get("api_key"),
            model=payload.get("model"),
        )
        path = urlparse(self.path).path
        try:
            if path == "/api/rag":
                RAG_ENGINE.load_manuals()
                res = RAG_ENGINE.answer_with_llm(payload.get("query", ""), client)
                self._send_json(res)
            elif path == "/api/extract":
                recs = extract_records_with_llm(payload.get("raw_text", ""), client)
                info = export_records_to_excel(recs, os.path.join("output", "maintenance_ledger.xlsx"))
                self._send_json({"records": recs, "excel": info})
            else:
                self.send_error(404)
        except Exception as e:
            self._send_json({"error": str(e)}, 400)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    print(f"启动成功：请在浏览器打开 http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
