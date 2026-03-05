import os
import yaml
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)

class RepoContentAnalyzer:
    
    def __init__(self, repo_path: str, root_folder: str = "business-central"):
        self.repo_path = Path(repo_path)
        self.target_dir = self.repo_path / root_folder
        self.stats = {
            "total_files": 0,
            "skipped_files": 0,
            "modules_found": defaultdict(int),
            "countries_found": defaultdict(int)
        }

    def parse_frontmatter(self, content: str) -> Dict[str, Any]:
        try:
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    return yaml.safe_load(parts[1]) or {}
        except Exception as e:
            logger.warning(f"Frontmatter parse error: {e}")
        return {}

    def extract_features(self, file_path: Path) -> Optional[Dict[str, Any]]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            frontmatter = self.parse_frontmatter(content)
            relative_path = file_path.relative_to(self.target_dir)
            path_parts = relative_path.parts
            module = path_parts[0] if path_parts else "General"

            country = "Global"
            is_local = False
            if "LocalFunctionality" in path_parts:
                try:
                    loc_index = path_parts.index("LocalFunctionality")
                    if len(path_parts) > loc_index + 1:
                        country = path_parts[loc_index + 1]
                        is_local = True
                except ValueError:
                    pass

            self.stats["countries_found"][country] += 1
            if not is_local:
                self.stats["modules_found"][module] += 1

            return {
                "file_path": str(file_path),
                "filename": file_path.name,
                "title": frontmatter.get("title", file_path.stem.replace("-", " ").title()),
                "description": frontmatter.get("description", ""),
                "ms_topic": frontmatter.get("ms.topic", "conceptual"),
                "module": module,
                "country": country,
                "is_localization": is_local,
                "content_length": len(content),
                "raw_content": content
            }
        except Exception as e:
            logger.error(f"Error processing {file_path.name}: {e}")
            self.stats["skipped_files"] += 1
            return None

    def scan_repository(self) -> List[Dict[str, Any]]:
        if not self.target_dir.exists():
            logger.error(f"Target directory not found: {self.target_dir}")
            return []

        analyzed_files = []
        logger.info(f"Scanning: {self.target_dir}")

        for root, dirs, files in os.walk(self.target_dir):
            if "includes" in root:
                continue
            for file in files:
                if file.endswith(".md"):
                    file_path = Path(root) / file
                    features = self.extract_features(file_path)
                    if features:
                        analyzed_files.append(features)
                        self.stats["total_files"] += 1
                        if self.stats["total_files"] % 500 == 0:
                            logger.info(f"{self.stats['total_files']} files processed...")

        logger.info(f"Scan complete. Total: {self.stats['total_files']} files.")
        return analyzed_files
