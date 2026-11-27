"""PDF Equipment Manual RAG Engine (BM25 Retrieval + Real LLM Grounded QA).

Reads real English/Chinese PLC, Robot, or Die-Casting PDF manuals from manuals/,
indexes chunks with exact page numbers, retrieves top-K passages, and calls the
configured LLM API to generate strictly grounded troubleshooting instructions
with [Filename P.Page] citations.
"""

import math
import os
import re
from collections import Counter
from pypdf import PdfReader


def tokenize(text):
    clean = (text or "").lower()
    words = re.findall(r"[a-z0-9_-]{2,}", clean)
    zh = "".join(re.findall(r"[\u4e00-\u9fa5]+", clean))
    zh_grams = []
    for i in range(len(zh)):
        zh_grams.append(zh[i])
        if i + 1 < len(zh):
            zh_grams.append(zh[i : i + 2])
    return words + zh_grams


class ManualRAG:
    def __init__(self, manuals_dir="manuals", chunk_size=700, overlap=120):
        self.manuals_dir = manuals_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = []  # [{"source": str, "page": int, "text": str, "tokens": Counter}]
        self.df = Counter()
        self.avgdl = 1.0

    def load_manuals(self):
        self.chunks = []
        self.df = Counter()
        if not os.path.isdir(self.manuals_dir):
            return 0

        for fname in sorted(os.listdir(self.manuals_dir)):
            if not fname.lower().endswith(".pdf"):
                continue
            fpath = os.path.join(self.manuals_dir, fname)
            reader = PdfReader(fpath)
            for page_idx, page in enumerate(reader.pages, start=1):
                raw_text = (page.extract_text() or "").strip()
                if not raw_text:
                    continue
                # Split long page text into overlapping chunks
                start = 0
                while start < len(raw_text):
                    segment = raw_text[start : start + self.chunk_size].strip()
                    if segment:
                        toks = tokenize(segment)
                        tf = Counter(toks)
                        self.chunks.append({
                            "source": fname,
                            "page": page_idx,
                            "text": segment,
                            "tf": tf,
                            "len": len(toks),
                        })
                        for t in tf:
                            self.df[t] += 1
                    if start + self.chunk_size >= len(raw_text):
                        break
                    start += max(1, self.chunk_size - self.overlap)

        total_len = sum(c["len"] for c in self.chunks)
        self.avgdl = (total_len / len(self.chunks)) if self.chunks else 1.0
        return len(self.chunks)

    def retrieve(self, query, top_k=4):
        if not self.chunks:
            self.load_manuals()
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        n_docs = len(self.chunks)
        k1, b = 1.5, 0.75
        scored = []
        for chunk in self.chunks:
            score = 0.0
            dl = chunk["len"] or 1
            for qt in q_tokens:
                if qt not in chunk["tf"]:
                    continue
                df = self.df[qt]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = chunk["tf"][qt]
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self.avgdl))
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "score": round(s, 3),
                "source": c["source"],
                "page": c["page"],
                "text": c["text"],
            }
            for s, c in scored[:top_k]
        ]

    def answer_with_llm(self, query, llm_client, top_k=4):
        passages = self.retrieve(query, top_k=top_k)
        if not passages:
            return {
                "answer": "未在 manuals/ 目录下的 PDF 手册中检索到相关原文片段，请确认已放入对应设备的 PDF 手册或更换报警码关键词。",
                "citations": [],
            }

        context_blocks = []
        for idx, p in enumerate(passages, start=1):
            context_blocks.append(f"[片段{idx} | 来源: {p['source']} 第{p['page']}页]\n{p['text']}")
        context_str = "\n\n".join(context_blocks)

        system_prompt = (
            "你是一名工业压铸车间电气自动化工程师助手。你必须严格依据提供的英文或中文设备手册原文回答故障排查问题。\n"
            "硬性规则：\n"
            "1. 所有报警含义、端子号、电压/阻值参数、备件型号必须来自提供的手册片段，严禁编造。\n"
            "2. 每条排查步骤末尾必须标注原文出处，例如 [手册名 P.页码]。\n"
            "3. 若手册片段缺少某项信息，明确说明“手册未提及”。\n"
            "4. 按【安全提醒(LOTO)】【报警含义】【分段排查步骤】【涉及端子与备件】四部分用中文简明输出。"
        )
        user_prompt = f"现场故障/报警查询：{query}\n\n检索到的设备手册原文片段：\n{context_str}"
        answer = llm_client.chat(system_prompt, user_prompt, temperature=0.1)
        return {"answer": answer, "citations": passages}
