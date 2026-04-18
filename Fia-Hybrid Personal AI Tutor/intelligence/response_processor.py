"""
FIA Response Processor - Clean and format LLM output for speech.

Strips markdown, enforces sentence limits, ensures conversational tone,
and splits text for sentence-level TTS streaming.
"""

import re

import config
from utils.logger import get_logger

log = get_logger("response")


class ResponseProcessor:
    """Cleans raw LLM output for natural voice synthesis."""

    def clean(self, raw_text: str, strategy: str | None = None) -> str:
        """
        Clean and format raw LLM text for speech synthesis.

        Processing steps:
        1. Strip markdown formatting
        2. Remove code blocks and URLs
        3. Normalize whitespace
        4. Enforce sentence limit
        5. Ensure conversational tone
        6. Strategy-specific adjustments
        """
        if not raw_text:
            return ""

        text = raw_text.strip()

        # 1. Remove code blocks (```...```)
        text = re.sub(r"```[\s\S]*?```", "", text)
        # Remove inline code (`...`)
        text = re.sub(r"`([^`]+)`", r"\1", text)

        # 2. Remove markdown formatting
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # **bold**
        text = re.sub(r"\*(.+?)\*", r"\1", text)       # *italic*
        text = re.sub(r"__(.+?)__", r"\1", text)       # __bold__
        text = re.sub(r"_(.+?)_", r"\1", text)         # _italic_
        text = re.sub(r"#{1,6}\s*", "", text)           # ## headings
        text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullet points
        text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE) # numbered lists

        # 3. Remove URLs
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"www\.\S+", "", text)

        # 4. Remove special characters that sound weird in TTS
        text = re.sub(r"[~^|\\]", "", text)
        text = re.sub(r"[<>{}[\]]", "", text)

        # 5. Normalize whitespace
        text = re.sub(r"\n+", " ", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = text.strip()

        # 6. Enforce sentence limit for speech-friendly output
        sentences = self.split_sentences(text)
        if len(sentences) > config.MAX_RESPONSE_SENTENCES:
            text = " ".join(sentences[: config.MAX_RESPONSE_SENTENCES])
            log.debug(
                f"Truncated response from {len(sentences)} to {config.MAX_RESPONSE_SENTENCES} sentences"
            )

        # 7. Strategy-specific behavior is primarily guided by the system prompt.
        # Do not force-append generic questions; it can make responses feel abrupt.

        return text

    def split_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences for streaming TTS.
        Handles common abbreviations to avoid false splits.
        """
        if not text:
            return []

        # Protect common abbreviations from splitting
        protected = text
        abbreviations = [
            "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.",
            "e.g.", "i.e.", "etc.", "vs.",
            "U.S.", "U.K.",
        ]
        replacements = {}
        for i, abbr in enumerate(abbreviations):
            placeholder = f"__ABBR{i}__"
            replacements[placeholder] = abbr
            protected = protected.replace(abbr, placeholder)

        # Split on sentence boundaries
        parts = re.split(r"(?<=[.!?۔؟])\s+", protected)

        # Restore abbreviations
        result = []
        for part in parts:
            for placeholder, original in replacements.items():
                part = part.replace(placeholder, original)
            part = part.strip()
            if part:
                result.append(part)

        return result
