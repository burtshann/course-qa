"""Additional deterministic vetoes, evaluated separately from the frozen first pass."""
import re

from courseqa.local_reader import Reader
from courseqa.zh import LEXICON, chinese_terms


def complete(question, quote):
    # A single extract does not safely cover two separate requests. Ask for separate lines.
    parts = [s.strip() for s in re.split(r"[？?；;，,。\n]+", question) if s.strip()]
    cues = r"什么|多少|哪些|哪个|怎样|如何|为什么|为何|哪里|能否|是否|吗|怎么|何时|哪种"
    if sum(bool(re.search(cues, s)) for s in parts) > 1:
        return False
    if re.search(r"[?？；;]\s*\w", question):
        return False
    if re.search(r"区别|比较|对比|差异|不同|异同|difference|compare", question, re.I):
        # For comparisons, require evidence for each named operand, not just shared words.
        sides = re.split(r"和|与|及|、|\b(?:and|vs|versus)\b", question, flags=re.I)
        if len(sides) < 2:
            return False
        words = set(chinese_terms(quote))
        for side in sides:
            concepts = [k for k in chinese_terms(side) if k in LEXICON and LEXICON[k]]
            anchors = {LEXICON[c].split()[0] for c in concepts}
            identifiers = {w.casefold() for w in re.findall("[a-zA-Z_]+", side)
                           if w.lower() not in {"compare","difference","between","the","what","is","in","python"}}
            required = anchors | identifiers
            if not required or not required <= words:
                return False
    return True


class DemoReader(Reader):
    def verify(self, question, quote, cited):
        if not super().verify(question, quote, cited) or not complete(question, quote):
            return False
        return self.localize(question, quote, cited)

    def localize(self, question, quote, cited):
        # Single identifiers and numeric values do not require translation.
        if not (re.search("[一-鿿]", question) and not re.search("[一-鿿]", self.explanation)
                and len(re.findall("[a-zA-Z]{2,}", self.explanation)) >= 3):
            return True
        self.explanation = self.call(
            "translate", "将英文答案译成一句简体中文，只给译文，保留代码、运算符和数值，禁止添加新事实。",
            self.explanation, r'root ::= [^\n\r]{1,110}', 80)
        return bool(re.search("[一-鿿]", self.explanation)) and super().verify(question, quote, cited)
