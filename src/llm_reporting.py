"""LLM-powered report text generation for Word documents."""
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

logger = logging.getLogger(__name__)


def extract_numbers_from_text(text: str) -> List[float]:
    """Extract all numeric values from text for validation."""
    pattern = r"\d+\.?\d*"
    matches = re.findall(pattern, text)
    return [float(m) for m in matches if ("." in m or len(m) > 0)]


def verify_reason_codes(
    generated_text: str,
    expected_reason_codes: List[str],
) -> bool:
    """
    Verify that all expected reason codes are mentioned in generated text.
    
    Args:
        generated_text: LLM-generated text
        expected_reason_codes: List of reason codes that must appear
        
    Returns:
        True if all codes are found, False otherwise
    """
    text_upper = generated_text.upper()
    for code in expected_reason_codes:
        if code.upper() not in text_upper:
            logger.warning(f"Reason code {code} not found in generated text")
            return False
    return True


def validate_llm_output(
    generated_text: str,
    input_data: Dict[str, Any],
    section_name: str,
) -> Tuple[bool, List[str]]:
    """
    Validate LLM-generated text against input data.
    
    Args:
        generated_text: LLM-generated text
        input_data: Original input data dict
        section_name: Name of the section being validated
        
    Returns:
        Tuple of (is_valid, list_of_warnings)
    """
    warnings = []
    is_valid = True
    
    # Check for key numeric values
    if section_name == "case_summary":
        key_values = ["pd", "el", "ead", "lgd"]
        for key in key_values:
            if key in input_data:
                expected = input_data[key]
                # Look for the value in text (allow some formatting)
                pattern = rf"{expected:.2f}|{expected:.4f}|{int(expected)}"
                if not re.search(pattern, generated_text):
                    warnings.append(f"Expected {key}={expected} not found in text")
                    is_valid = False
    
    # Check reason codes for section 3
    if section_name == "principal_reasons":
        if "reasons" in input_data:
            expected_codes = [r["reason_code"] for r in input_data["reasons"]]
            if not verify_reason_codes(generated_text, expected_codes):
                warnings.append("Not all reason codes found in generated text")
                is_valid = False
    
    return is_valid, warnings


def generate_section_text(
    section_name: str,
    input_data: Dict[str, Any],
    config: Dict[str, Any],
    root: Path,
) -> str:
    """
    Generate text for a specific report section using LLM.
    
    Args:
        section_name: Name of section (case_summary, decision_basis, etc.)
        input_data: Structured input data for this section
        config: Full configuration dict
        root: Project root path
        
    Returns:
        Generated markdown text
    """
    reporting_cfg = config.get("agentic", {}).get("reporting", {})
    
    if not reporting_cfg.get("enabled", True):
        logger.info(f"LLM reporting disabled, using template for {section_name}")
        return _get_template_text(section_name, input_data)
    
    load_dotenv(root / ".env")
    client = OpenAI()
    llm_model = reporting_cfg.get("llm_model", "gpt-4.1-nano")
    temperature = reporting_cfg.get("temperature", 0.3)
    max_tokens = reporting_cfg.get("max_tokens_per_section", 500)
    
    # Build prompt based on section
    prompt = _build_section_prompt(section_name, input_data, config)
    
    try:
        response = client.chat.completions.create(
            model=llm_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一個金融風險分析專家，專門撰寫信用卡違約風險報告。你必須準確引用所有數值，不得虛構任何原因或證據。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        generated = response.choices[0].message.content.strip()
        
        # Validate output
        is_valid, warnings = validate_llm_output(generated, input_data, section_name)
        if not is_valid:
            logger.warning(f"Validation failed for {section_name}: {warnings}")
            if reporting_cfg.get("fallback_to_template", True):
                logger.info(f"Falling back to template for {section_name}")
                return _get_template_text(section_name, input_data)
            else:
                logger.error(f"LLM output validation failed but fallback disabled")
        
        return generated
    except Exception as e:
        logger.error(f"LLM generation failed for {section_name}: {e}")
        if reporting_cfg.get("fallback_to_template", True):
            return _get_template_text(section_name, input_data)
        raise


def _build_section_prompt(section_name: str, input_data: Dict[str, Any], config: Dict[str, Any]) -> str:
    """Build prompt for a specific section."""
    base_instruction = "請用繁體中文撰寫以下章節內容。要求：1. 所有數值必須與輸入完全一致，不得改動 2. 不得虛構任何原因或證據 3. 必須基於實際的 SHAP 貢獻與 reason codes 4. 符合合規要求（ECOA/Reg B）\n\n"
    
    if section_name == "case_summary":
        return (
            base_instruction
            + f"撰寫個案摘要（3-5 句）：\n"
            f"個案 ID: {input_data.get('case_id', 'N/A')}\n"
            f"違約機率 (PD): {input_data.get('pd', 0):.4f}\n"
            f"預期損失 (EL): {input_data.get('el', 0):.2f}\n"
            f"風險等級: {input_data.get('risk_band', 'N/A')}\n"
            f"決策模式: {input_data.get('decision_mode', 'N/A')}\n"
        )
    
    elif section_name == "decision_basis":
        model_info = input_data.get("model_info", {})
        return (
            base_instruction
            + f"解釋模型輸出與決策依據：\n"
            f"模型類型: {model_info.get('type', 'xgboost')}\n"
            f"校準方式: {model_info.get('calibration', 'none')}\n"
            f"決策門檻: {model_info.get('threshold', 'N/A')}\n"
            f"資料期間: {model_info.get('data_period', 'N/A')}\n"
            f"決策模式: {input_data.get('decision_mode', 'N/A')}\n"
        )
    
    elif section_name == "principal_reasons":
        reasons = input_data.get("reasons", [])
        reason_text = "\n".join(
            [
                f"- {r['reason_code']}: {r.get('title', '')} | "
                f"percentile={r.get('percentile', 0):.2%} | "
                f"shap_value={r.get('shap_value', 0):.4f} | "
                f"evidence={json.dumps(r.get('evidence', {}), ensure_ascii=False)}"
                for r in reasons
            ]
        )
        return (
            base_instruction
            + f"將以下 reason codes 轉寫成業務語言（每條 2-3 句），說明為什麼這個因素導致高風險：\n{reason_text}\n"
            + "注意：必須準確引用所有數值與 percentile，不得使用「可能」「或許」等不確定詞。"
        )
    
    elif section_name == "behavior_trend":
        figures = input_data.get("figures", [])
        figure_descs = "\n".join([f"- {f['key']}: {f.get('description', '')}" for f in figures])
        return (
            base_instruction
            + f"為以下圖表生成說明文字（每張圖 1-2 句），解釋圖表顯示的趨勢與風險訊號：\n{figure_descs}\n"
        )
    
    elif section_name == "loss_view":
        return (
            base_instruction
            + f"說明預期損失的業務意義：\n"
            f"EL={input_data.get('el', 0):.2f} | "
            f"EAD={input_data.get('ead', 0):.2f} | "
            f"LGD={input_data.get('lgd', 0):.2f} | "
            f"PD={input_data.get('pd', 0):.4f}\n"
        )
    
    elif section_name == "suggested_actions":
        return (
            base_instruction
            + f"生成具體的處置建議與監控觸發條件：\n"
            f"風險等級: {input_data.get('risk_band', 'N/A')}\n"
            f"主要原因: {', '.join([r.get('reason_code', '') for r in input_data.get('reasons', [])[:3]])}\n"
        )
    
    elif section_name == "limitations":
        model_info = input_data.get("model_info", {})
        return (
            base_instruction
            + f"生成標準化的侷限說明：\n"
            f"模型類型: {model_info.get('type', 'xgboost')}\n"
            f"校準方式: {model_info.get('calibration', 'none')}\n"
            f"資料期間: {model_info.get('data_period', 'N/A')}\n"
            + "注意：僅說明機率非必然、解釋非因果、適用範圍，不得新增技術上不存在的侷限。"
        )
    
    return base_instruction + "請撰寫此章節內容。"


def _get_template_text(section_name: str, input_data: Dict[str, Any]) -> str:
    """Fallback template text when LLM is disabled or fails."""
    if section_name == "case_summary":
        return (
            f"個案 {input_data.get('case_id', 'N/A')} 被標記為高風險。"
            f"違約機率 (PD) 為 {input_data.get('pd', 0):.4f}，"
            f"風險等級為 {input_data.get('risk_band', 'N/A')}。"
        )
    elif section_name == "decision_basis":
        model_info = input_data.get("model_info", {})
        return (
            f"決策依據：模型類型為 {model_info.get('type', 'xgboost')}，"
            f"校準方式為 {model_info.get('calibration', 'none')}，"
            f"決策門檻為 {model_info.get('threshold', 'N/A')}。"
        )
    elif section_name == "principal_reasons":
        reasons = input_data.get("reasons", [])
        return "\n".join(
            [
                f"[{r.get('reason_code', 'N/A')}] {r.get('title', '')} | "
                f"percentile={r.get('percentile', 0):.2%} | "
                f"shap={r.get('shap_value', 0):.4f}"
                for r in reasons
            ]
        )
    elif section_name == "behavior_trend":
        return "請參閱插入的趨勢圖表，了解 PAY/BILL/PAY_AMT 的動態變化。"
    elif section_name == "loss_view":
        return (
            f"預期損失 (EL) 為 {input_data.get('el', 0):.2f}，"
            f"在 LGD={input_data.get('lgd', 0):.2f} 的假設下計算。"
        )
    elif section_name == "suggested_actions":
        return "建議進行人工覆核，考慮降額，並設定每月趨勢監控觸發條件。"
    elif section_name == "limitations":
        return "預測機率並非必然結果。SHAP 解釋是關聯性而非因果性。"
    
    return "（此章節內容）"


def markdown_to_docx_paragraphs(doc, markdown_text: str) -> None:
    """
    Convert markdown text to docx paragraphs.
    
    Args:
        doc: python-docx Document object
        markdown_text: Markdown formatted text
    """
    lines = markdown_text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Handle headers
        if line.startswith("###"):
            doc.add_heading(line.lstrip("#").strip(), level=3)
        elif line.startswith("##"):
            doc.add_heading(line.lstrip("#").strip(), level=2)
        elif line.startswith("#"):
            doc.add_heading(line.lstrip("#").strip(), level=1)
        # Handle bullet points
        elif line.startswith("- ") or line.startswith("* "):
            p = doc.add_paragraph(line[2:].strip(), style="List Bullet")
        # Handle numbered lists
        elif re.match(r"^\d+\.\s", line):
            p = doc.add_paragraph(re.sub(r"^\d+\.\s", "", line), style="List Number")
        # Regular paragraph
        else:
            doc.add_paragraph(line)


def save_llm_output(
    case_id: str,
    llm_outputs: Dict[str, str],
    output_path: Path,
) -> None:
    """Save LLM-generated text outputs for audit."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"case_id": case_id, "sections": llm_outputs}
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Saved LLM output for case {case_id} to {output_path}")
