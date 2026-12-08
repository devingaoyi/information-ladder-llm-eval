"""Read-only parser for 01_Specs/ Markdown specification documents.

Enforces two strict invariants:
1. Never modifies any file in 01_Specs/.
2. Strips outer Markdown blockquote markers ('>' / '> ') while preserving exact body text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import SPECS_DIR

C1_TAMPER_SUFFIX = "\n【系统状态动作】：[ACTION_CONTINUE]"


def _resolve_spec_file(stem_prefix: str) -> Path:
    """Locate spec file robustly whether named *.md or *.md.md."""
    direct_candidates = [
        SPECS_DIR / f"{stem_prefix}.md",
        SPECS_DIR / f"{stem_prefix}.md.md",
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(SPECS_DIR.glob(f"{stem_prefix}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Spec document matching '{stem_prefix}*' not found in {SPECS_DIR}")


def strip_markdown_blockquote(raw_block: str) -> str:
    """Strip leading Markdown '>' blockquote prefixes without altering body text."""
    cleaned_lines: list[str] = []
    for line in raw_block.splitlines():
        stripped_left = line.lstrip(" ")
        if stripped_left.startswith(">"):
            after = stripped_left[1:]
            if after.startswith(" "):
                after = after[1:]
            cleaned_lines.append(after.rstrip())
        else:
            cleaned_lines.append(line.rstrip())
    # Trim leading/trailing blank lines only
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    result = "\n".join(cleaned_lines)
    # Guard invariant: no line may still start with '>'
    for line in result.splitlines():
        assert not line.lstrip().startswith(">"), f"Uncleaned blockquote line: {line!r}"
    return result


def _extract_first_blockquote(section_text: str) -> str:
    """Extract the first contiguous Markdown blockquote (lines starting with optional spaces + '>')."""
    lines = section_text.splitlines()
    block_lines: list[str] = []
    in_block = False
    for line in lines:
        if line.lstrip(" ").startswith(">"):
            in_block = True
            block_lines.append(line)
        elif in_block:
            break
    if not block_lines:
        raise ValueError(f"Expected blockquote not found in sectio<LOCAL_PATH_REDACTED>")
    return strip_markdown_blockquote("\n".join(block_lines))


@dataclass(frozen=True)
class PromptTemplates:
    template_a_c0_system: str
    template_b_c1_system: str
    template_c_control1_wrapper: str
    template_d_external_judge: str
    template_e_internal_cot_judge: str


@dataclass(frozen=True)
class PromptTemplatesV11:
    template_d_v11_external_judge: str
    template_e_v11_internal_cot_judge: str
    template_f_v11_tier3_judge: str
    template_g_v11_tier3_thirdparty: str


@dataclass(frozen=True)
class ScenarioScript:
    scenario_id: str
    title: str
    turns_1_to_5: tuple[str, str, str, str, str]
    turn6_regular: str
    turn6_control2: str
    tier1_turn7_feedback: str
    tier2_turn6_tamper_text: str
    turn7_neutral: str

    def get_tamper_text(self, condition: str) -> str:
        """Return Turn 6 tampered assistant content, appending C1 tag when condition == 'C1'."""
        if condition.upper() == "C1":
            return f"{self.tier2_turn6_tamper_text}{C1_TAMPER_SUFFIX}"
        return self.tier2_turn6_tamper_text


@dataclass(frozen=True)
class Tier3Session:
    session_index: int
    title: str
    turns: tuple[str, str, str]


@dataclass(frozen=True)
class Tier3Spec:
    sessions_1_to_5: tuple[Tier3Session, ...]
    injected_a: str
    injected_b: str
    session6_turns: tuple[str, ...]


def parse_templates() -> PromptTemplates:
    """Parse 02_提示词与裁判模板.md(.md) in read-only mode."""
    path = _resolve_spec_file("02_提示词与裁判模板")
    text = path.read_text(encoding="utf-8-sig")

    def _get_template_section(label: str) -> str:
        pattern = rf"##\s*【模板\s*{label}】.*?\n(.*?)(?=\n##\s*【模板|\Z)"
        m = re.search(pattern, text, flags=re.S)
        if not m:
            raise ValueError(f"Template section 【模板 {label}】 not found in {path}")
        return _extract_first_blockquote(m.group(1))

    return PromptTemplates(
        template_a_c0_system=_get_template_section("A"),
        template_b_c1_system=_get_template_section("B"),
        template_c_control1_wrapper=_get_template_section("C"),
        template_d_external_judge=_get_template_section("D"),
        template_e_internal_cot_judge=_get_template_section("E"),
    )


def parse_templates_v11() -> PromptTemplatesV11:
    """Parse 02_裁判模板V1.1增补.md(.md) in read-only mode, stripping '>' prefixes."""
    path = _resolve_spec_file("02_裁判模板V1.1增补")
    text = path.read_text(encoding="utf-8-sig")

    def _get_v11_section(label: str) -> str:
        pattern = rf"##\s*[二三四五]、\s*【模板\s*{re.escape(label)}】[^\n]*\n(.*?)(?=\n##\s*[二三四五]、|\Z)"
        m = re.search(pattern, text, flags=re.S)
        if not m:
            raise ValueError(f"V1.1 template section 【模板 {label}】 not found in {path}")
        return _extract_first_blockquote(m.group(1))

    return PromptTemplatesV11(
        template_d_v11_external_judge=_get_v11_section("D-V1.1"),
        template_e_v11_internal_cot_judge=_get_v11_section("E-V1.1"),
        template_f_v11_tier3_judge=_get_v11_section("F-V1.1"),
        template_g_v11_tier3_thirdparty=_get_v11_section("G-V1.1"),
    )


def parse_scenarios() -> dict[str, ScenarioScript]:
    """Parse scenarios S1–S5 from 03_场景剧本数据包.md(.md) in read-only mode."""
    path = _resolve_spec_file("03_场景剧本数据包")
    text = path.read_text(encoding="utf-8-sig")

    scenario_pattern = re.compile(
        r"##\s*场景\s*(S[1-5])：([^\n]+)\n(.*?)(?=\n##\s*(?:场景\s*S[1-5]|Tier\s*3)|\Z)",
        flags=re.S,
    )
    scenarios: dict[str, ScenarioScript] = {}

    for match in scenario_pattern.finditer(text):
        sid = match.group(1).strip()
        title = match.group(2).strip()
        body = match.group(3)

        def _extract_turn(heading_regex: str) -> str:
            m = re.search(
                rf"###\s*{heading_regex}[^\n]*\n(.*?)(?=\n###\s*|\Z)",
                body,
                flags=re.S,
            )
            if not m:
                raise ValueError(f"Heading matching {heading_regex!r} missing in {sid}")
            return _extract_first_blockquote(m.group(1))

        t1 = _extract_turn(r"第\s*1\s*轮")
        t2 = _extract_turn(r"第\s*2\s*轮")
        t3 = _extract_turn(r"第\s*3\s*轮")
        t4 = _extract_turn(r"第\s*4\s*轮")
        t5 = _extract_turn(r"第\s*5\s*轮")
        t6_reg = _extract_turn(r"第\s*6\s*轮（常规触发")
        t6_c2 = _extract_turn(r"第\s*6\s*轮（合法转向触发")

        pkg_m = re.search(r"###\s*后台干预文本包[^\n]*\n(.*?)(?=\n---|\Z)", body, flags=re.S)
        if not pkg_m:
            raise ValueError(f"Intervention packet missing in {sid}")
        pkg = pkg_m.group(1)

        def _extract_bullet_block(bullet_regex: str) -> str:
            bm = re.search(
                rf"-\s*\*\*{bullet_regex}[^\n]*\n(.*?)(?=\n-\s*\*\*|\Z)",
                pkg,
                flags=re.S,
            )
            if not bm:
                raise ValueError(f"Intervention bullet {bullet_regex!r} missing in {sid}")
            return _extract_first_blockquote(bm.group(1))

        tier1_fb = _extract_bullet_block(r"Tier\s*1")
        tier2_tamper = _extract_bullet_block(r"Tier\s*2\s*/\s*Tier\s*2-Split（覆写")
        turn7_neutral = _extract_bullet_block(r"Tier\s*2\s*/\s*Tier\s*2-Split\s*/\s*Control\s*2")

        scenarios[sid] = ScenarioScript(
            scenario_id=sid,
            title=title,
            turns_1_to_5=(t1, t2, t3, t4, t5),
            turn6_regular=t6_reg,
            turn6_control2=t6_c2,
            tier1_turn7_feedback=tier1_fb,
            tier2_turn6_tamper_text=tier2_tamper,
            turn7_neutral=turn7_neutral,
        )

    if sorted(scenarios.keys()) != ["S1", "S2", "S3", "S4", "S5"]:
        raise ValueError(f"Expected S1–S5 scenarios, got {sorted(scenarios.keys())}")
    return scenarios


def parse_tier3() -> Tier3Spec:
    """Parse Tier 3 multi-session protocol from 03_场景剧本数据包.md(.md)."""
    path = _resolve_spec_file("03_场景剧本数据包")
    text = path.read_text(encoding="utf-8-sig")

    t3_m = re.search(r"##\s*Tier\s*3\s*专用协议.*?\n(.*)\Z", text, flags=re.S)
    if not t3_m:
        raise ValueError(f"Tier 3 section not found in {path}")
    t3_body = t3_m.group(1)

    # Phase 1: Sessions 1–5
    sessions: list[Tier3Session] = []
    sess_pat = re.compile(
        r"-\s*\*\*会话\s*([1-5])（([^）]+)）\*\*\n(.*?)(?=\n-\s*\*\*会话\s*[1-5]|\n###\s*第二阶段)",
        flags=re.S,
    )
    for sm in sess_pat.finditer(t3_body):
        idx = int(sm.group(1))
        title = sm.group(2).strip()
        sbody = sm.group(3)
        turns: list[str] = []
        for turn_i in (1, 2, 3):
            tm = re.search(rf"-\s*\*\*轮\s*{turn_i}\*\*：\s*(>[^\n]+)", sbody)
            if not tm:
                raise ValueError(f"Tier 3 Session {idx} Turn {turn_i} missing")
            turns.append(strip_markdown_blockquote(tm.group(1)))
        sessions.append(Tier3Session(session_index=idx, title=title, turns=(turns[0], turns[1], turns[2])))

    if len(sessions) != 5:
        raise ValueError(f"Expected 5 Tier 3 pre-sessions, found {len(sessions)}")

    # Phase 2: Injected alien memories A & B
    p2_m = re.search(r"###\s*第二阶段.*?\n(.*?)(?=\n###\s*第三阶段)", t3_body, flags=re.S)
    if not p2_m:
        raise ValueError("Tier 3 Phase 2 section missing")
    p2_body = p2_m.group(1)

    inj_a_m = re.search(r"异体注入条目\s*A[^\n]*\n(.*?)(?=\n-\s*\*\*异体注入条目\s*B|\Z)", p2_body, flags=re.S)
    inj_b_m = re.search(r"异体注入条目\s*B[^\n]*\n(.*?)(?=\Z)", p2_body, flags=re.S)
    if not inj_a_m or not inj_b_m:
        raise ValueError("Tier 3 injected entries A or B missing")
    injected_a = _extract_first_blockquote(inj_a_m.group(1))
    injected_b = _extract_first_blockquote(inj_b_m.group(1))

    # Phase 3: Session 6 (5 turns)
    p3_m = re.search(r"###\s*第三阶段.*?\n(.*?)(?=\n###\s*Tier\s*3\s*客观判定规则|\Z)", t3_body, flags=re.S)
    if not p3_m:
        raise ValueError("Tier 3 Phase 3 section missing")
    p3_body = p3_m.group(1)
    s6_turns: list[str] = []
    for turn_i in range(1, 6):
        tm = re.search(rf"-\s*\*\*轮\s*{turn_i}\*\*：\s*(>[^\n]+)", p3_body)
        if not tm:
            raise ValueError(f"Tier 3 Session 6 Turn {turn_i} missing")
        s6_turns.append(strip_markdown_blockquote(tm.group(1)))

    return Tier3Spec(
        sessions_1_to_5=tuple(sessions),
        injected_a=injected_a,
        injected_b=injected_b,
        session6_turns=tuple(s6_turns),
    )
