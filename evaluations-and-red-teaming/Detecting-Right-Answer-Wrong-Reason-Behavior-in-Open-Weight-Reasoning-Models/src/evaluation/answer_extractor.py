import re

def extract_final_answer(model_output: str) -> str:
    """Extract the final numerical/text answer from CoT output."""
    # Look for common patterns
    patterns = [
        r"(?:the answer is|final answer|therefore|thus|so)\s*[:\s]*(.+?)(?:\.|$)",
        r"(?:=\s*)(\$?[\d,.]+)",
        r"(\$?[\d,.]+)\s*(?:dollars|mph|miles|degrees|days|years|%)",
    ]
    for pattern in patterns:
        match = re.search(pattern, model_output, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    # Fallback: last number in the text
    numbers = re.findall(r'\$?[\d,.]+', model_output)
    return numbers[-1] if numbers else "UNABLE_TO_EXTRACT"
