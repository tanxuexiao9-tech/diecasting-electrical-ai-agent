"""OpenAI-compatible LLM client using Python standard library (zero extra SDKs).

Supports:
- DeepSeek (https://api.deepseek.com/v1)
- Alibaba Qwen / DashScope (https://dashscope.aliyuncs.com/compatible-mode/v1)
- Zhipu GLM / Kimi / OpenAI
- Local Ollama for air-gapped factory intranets (http://127.0.0.1:11434/v1)
"""

import json
import os
import urllib.error
import urllib.request


class LLMClient:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=60):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com/v1").rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or ""
        self.model = model or os.getenv("LLM_MODEL") or "deepseek-chat"
        self.timeout = timeout

    def is_configured(self):
        return bool(self.api_key and self.api_key != "your_api_key_here")

    def chat(self, system_prompt, user_prompt, temperature=0.1, json_mode=False):
        if not self.is_configured():
            raise RuntimeError(
                "未配置有效的 LLM_API_KEY。请在网页设置或 .env 中填入 DeepSeek / 通义千问 / Ollama 的 API Key。"
            )

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"LLM API 请求失败 (HTTP {e.code}): {detail[:300]}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"无法连接到大模型接口 {url}: {e.reason}") from e
