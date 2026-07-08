import os
from pathlib import Path

agents_dir = Path("agents")
for p in agents_dir.glob("*.py"):
    if p.name == "__init__.py": continue
    content = p.read_text(encoding="utf-8")
    if "import logging" not in content:
        # Add import logging and logger setup after from __future__ import annotations
        content = content.replace("from __future__ import annotations\n", "from __future__ import annotations\n\nimport logging\n")
        content = content.replace("from state import MatchingState\n", "from state import MatchingState\n\nlogger = logging.getLogger(__name__)\n")
        
        # Replace messages.append(...) with logger.info(...)
        # We'll just do a simple replacement for the standard pattern:
        # messages.append(\n        f"[
        import re
        content = re.sub(r'messages\.append\(\s*(f?"\[.*?)\)', r'msg = \1\n    logger.info(msg)\n    messages.append(msg)', content, flags=re.DOTALL)
        
        # Also replace errors.append(...) with logger.error(...)
        content = re.sub(r'errors\.append\((.*?)\)', r'logger.error(\1)\n            errors.append(\1)', content)
        
        p.write_text(content, encoding="utf-8")
        print(f"Updated {p.name}")
