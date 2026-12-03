"""
================================================================================
MODUL: src/llm_generator.py
DESKRIPSI: Local LLM Response Composer (Qwen/Qwen2.5-0.5B-Instruct)
================================================================================

Bertugas merangkai jawaban Bahasa Indonesia yang natural dan bebas (tidak kaku)
HANYA berdasarkan potongan fakta terstruktur dari `data/intent_responses.json`
yang telah diseleksi oleh Intent Classifier (Stage 1 Router).
"""

import json
import os
from typing import Any, Dict

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_LOCAL_LLM = "Qwen/Qwen2.5-0.5B-Instruct"


class LocalQwenResponder:
    """
    Wrapper ringan untuk Qwen/Qwen2.5-0.5B-Instruct sebagai perangkai jawaban
    berbasis fakta JSON (Fact-Grounded NLG).
    """

    def __init__(self, model_id: str = DEFAULT_LOCAL_LLM):
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: Any = None
        self.model: Any = None

    def load(self) -> "LocalQwenResponder":
        if self.model is not None and self.tokenizer is not None:
            return self
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        return self

    def generate_reply(
        self,
        user_question: str,
        facts: Dict[str, Any],
        max_new_tokens: int = 55,
        temperature: float = 0.4,
    ) -> str:
        """
        Hybrid Fact-Grounded NLG:
        Qwen2.5-0.5B menyusun kalimat pembuka yang natural & kontekstual sesuai gaya bahasa user,
        lalu digabung dengan fakta presisi dari JSON agar 0% halusinasi dan tetap cepat (~2-4 detik).
        """
        self.load()

        topics = ", ".join(k.replace("_", " ") for k in facts.keys())
        facts_body = format_facts_deterministic(facts)

        system_prompt = (
            "Kamu adalah asisten informasi pendaftaran kampus yang ramah dan santai. "
            "Tugasmu HANYA menulis 1 sampai 2 kalimat pembuka yang natural dalam Bahasa Indonesia "
            "untuk mengantarkan informasi yang sudah tersedia. "
            "DILARANG meminta maaf atau bilang data tidak tersedia."
        )
        user_prompt = (
            f"Pesan pengguna: \"{user_question}\"\n"
            f"Topik informasi yang akan ditampilkan di bawah: {topics}.\n"
            "Tulis 1 kalimat pembuka yang ramah dan nyambung:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        text_input = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text_input, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][input_len:]
        intro = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        # Guard jika model 0.5B tetap memunculkan kalimat penolakan
        refusal_markers = (
            "maaf",
            "tidak dapat",
            "tidak bisa",
            "belum tersedia",
            "tidak tersedia",
            "tidak mempunyai",
            "tidak memiliki data",
        )
        lower_intro = intro.lower()
        if not intro or any(m in lower_intro for m in refusal_markers):
            intro = f"Siap! Berikut informasi lengkap mengenai {topics} yang bisa kamu jadikan panduan:"

        return f"{intro}\n\n{facts_body}"


def format_facts_deterministic(facts: Dict[str, Any]) -> str:
    """
    Formatter cepat tanpa LLM (fallback / mode cepat) yang menyusun data JSON
    menjadi poin-poin Markdown yang rapi.
    """
    if not facts:
        return "Maaf, informasi tidak ditemukan."

    sections = []
    for intent_key, val in facts.items():
        title = intent_key.replace("_", " ").title()
        if isinstance(val, str):
            sections.append(f"**{title}:**\n{val}")
        elif isinstance(val, dict):
            lines = [f"**📌 {title}:**"]
            for k, v in val.items():
                label = k.replace("_", " ").title()
                if isinstance(v, list):
                    items = "\n".join([f"  - {item}" for item in v])
                    lines.append(f"- **{label}:**\n{items}")
                else:
                    lines.append(f"- **{label}:** {v}")
            sections.append("\n".join(lines))
        elif isinstance(val, list):
            items = "\n".join([f"- {item}" for item in val])
            sections.append(f"**📌 {title}:**\n{items}")
    return "\n\n".join(sections)
