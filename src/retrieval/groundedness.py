"""Four-dimensional groundedness / hallucination check.

Dimensions (weights in brackets):
  1. numeric consistency [0.35] -- every number/unit in the answer must appear
     in the cited evidence.
  2. citation consistency [0.30] -- every [C#] / patent id must map to a
     retrieved source.
  3. factual support [0.20] -- answer sentences must share content with evidence.
  4. logical consistency [0.15] -- answer sentences must be traceable to evidence
     (the answer is extractive by default, so this is a support ratio).

Low scores are reported, not used to hard-block generation: a detector failure
must not become the system's failure (degrade-to-neutral philosophy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set

CITE_RE = re.compile(r"\[(C\d+)\]")
PATENT_RE = re.compile(r"\b(?:CN|US)\d{5,}[A-Z0-9]*\b", re.I)
# Use ASCII word chars only: Python's \w matches CJK, which would skip
# numbers directly after Chinese text ("在900℃下" / "为123%").
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*(%|mg|ml|nm|°c|℃|mm|μm|kda|min|h|天|周|年|次|倍)?", re.I)
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")
BOILERPLATE = ("根据检索到的", "图谱扩展", "扩展只用于", "说明：", "[C", "以下结论", "证据不足")


@dataclass
class GroundednessReport:
    numeric_consistency: float = 1.0
    citation_consistency: float = 1.0
    factual_support: float = 1.0
    logical_consistency: float = 1.0
    quality_score: float = 1.0
    has_issues: bool = False
    issues: List[Dict[str, Any]] = field(default_factory=list)
    checked_claims: int = 0
    citations_checked: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "numeric_consistency": round(self.numeric_consistency, 3),
            "citation_consistency": round(self.citation_consistency, 3),
            "factual_support": round(self.factual_support, 3),
            "logical_consistency": round(self.logical_consistency, 3),
            "quality_score": round(self.quality_score, 3),
            "has_issues": self.has_issues,
            "checked_claims": self.checked_claims,
            "citations_checked": self.citations_checked,
            "issues": self.issues,
        }


def _tokens(text: str) -> Set[str]:
    return set(t.casefold() for t in TOKEN_RE.findall(text or ""))


def _normalize_number(value: str) -> str:
    value = value.replace(",", "").strip()
    try:
        return f"{float(value):.6g}"
    except ValueError:
        return value


class GroundednessChecker:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = {
            "numeric": 0.35,
            "citation": 0.30,
            "factual": 0.20,
            "logical": 0.15,
            **(weights or {}),
        }

    def check(
        self,
        answer: str,
        citations: List[Dict[str, Any]],
        evidence_texts: Optional[List[str]] = None,
    ) -> GroundednessReport:
        report = GroundednessReport()
        citations = citations or []
        by_id = {str(c.get("id")): c for c in citations}
        evidence = "\n".join(
            [str(c.get("snippet") or c.get("content") or "") for c in citations]
            + list(evidence_texts or [])
        )
        evidence_norm = evidence.casefold()
        evidence_numbers = {_normalize_number(m.group(1)) for m in NUMBER_RE.finditer(evidence)}

        # 1) numeric consistency
        answer_without_cites = CITE_RE.sub("", answer or "")
        # Citation metadata such as "（说明书，第12页，text）" is provenance,
        # not a factual claim; do not count its page number as unsupported.
        answer_without_cites = re.sub(r"（[^（）]*第\d+页[^（）]*）", "", answer_without_cites)
        numeric_total = numeric_valid = 0
        for match in NUMBER_RE.finditer(answer_without_cites):
            number = match.group(1)
            # Ignore tiny enumerations (1., 2.) and section numbering.
            if match.start() > 0 and answer_without_cites[match.start() - 1] == ".":
                continue
            if number in {"1", "2", "3", "4", "5"} and not match.group(2):
                # Could be an enumeration or a real small number; only flag if
                # it has a unit or is not at the start of a bullet.
                if re.match(r"^\s*$", answer_without_cites[max(0, match.start() - 2):match.start()]):
                    continue
            numeric_total += 1
            if _normalize_number(number) in evidence_numbers or f"{number}{match.group(2) or ''}".casefold() in evidence_norm:
                numeric_valid += 1
            else:
                report.issues.append({
                    "type": "numeric",
                    "claim": match.group(0),
                    "detail": "数值未在引用证据中找到",
                })
        if numeric_total:
            report.numeric_consistency = numeric_valid / numeric_total

        # 2) citation consistency
        refs = set(CITE_RE.findall(answer or ""))
        patent_ids = {c.get("patent_id", "").upper() for c in citations if c.get("patent_id")}
        cited_patents = {p.upper() for p in PATENT_RE.findall(answer or "")}
        invalid_refs = refs - set(by_id)
        invalid_patents = cited_patents - patent_ids
        report.citations_checked = len(refs) + len(cited_patents)
        bad = len(invalid_refs) + len(invalid_patents)
        report.citation_consistency = 1.0 if report.citations_checked == 0 else max(
            0.0, 1.0 - bad / report.citations_checked
        )
        for ref in sorted(invalid_refs):
            report.issues.append({"type": "citation", "claim": f"[{ref}]", "detail": "引用编号不存在"})
        for pid in sorted(invalid_patents):
            report.issues.append({"type": "citation", "claim": pid, "detail": "专利号未在检索结果中"})

        # 3) factual support + 4) logical consistency
        sentences = [s.strip() for s in re.split(r"(?<=[。！？\.\!\?])\s*|\n+", answer or "") if len(s.strip()) >= 15]
        supported = 0
        checked = 0
        for sentence in sentences:
            if any(sentence.startswith(prefix) or prefix in sentence[:20] for prefix in BOILERPLATE):
                continue
            checked += 1
            s_tokens = _tokens(sentence)
            if not s_tokens:
                continue
            overlap = len(s_tokens & _tokens(evidence)) / len(s_tokens)
            if overlap >= 0.15:
                supported += 1
            else:
                report.issues.append({
                    "type": "factual",
                    "claim": sentence[:120],
                    "detail": f"与引用证据的词项重叠仅 {overlap:.2f}",
                })
        report.checked_claims = checked
        support_ratio = 1.0 if checked == 0 else supported / checked
        report.factual_support = support_ratio
        # Extractive answers should be fully supported; generated answers are
        # checked with the same sentence-support ratio.
        report.logical_consistency = support_ratio

        report.quality_score = (
            self.weights["numeric"] * report.numeric_consistency
            + self.weights["citation"] * report.citation_consistency
            + self.weights["factual"] * report.factual_support
            + self.weights["logical"] * report.logical_consistency
        )
        report.has_issues = bool(report.issues)
        return report
