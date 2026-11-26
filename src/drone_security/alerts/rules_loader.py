"""YAML loader and validator for configurable security alert rules."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from drone_security.exceptions import ConfigurationError
from drone_security.schemas.alerts import AlertRule


class RulesLoader:
    """Loads and validates AlertRule definitions from YAML configuration."""

    @staticmethod
    def from_yaml(config_path: Path | str) -> list[AlertRule]:
        path = Path(config_path)
        if not path.exists():
            raise ConfigurationError(
                f"Alert rules config file not found: {path}",
                details={"config_path": str(path)},
            )
        try:
            raw_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            raw_rules = raw_data.get("rules", [])
            if not isinstance(raw_rules, list) or not raw_rules:
                raise ConfigurationError(
                    "Alert rules config must define a non-empty 'rules' list.",
                    details={"config_path": str(path)},
                )
            rules: list[AlertRule] = []
            seen_ids: set[str] = set()
            for item in raw_rules:
                rule = AlertRule.model_validate(item)
                if rule.rule_id in seen_ids:
                    raise ConfigurationError(
                        f"Duplicate rule_id '{rule.rule_id}' in '{path}'.",
                        details={"rule_id": rule.rule_id, "config_path": str(path)},
                    )
                seen_ids.add(rule.rule_id)
                rules.append(rule)
            return rules
        except ConfigurationError:
            raise
        except (yaml.YAMLError, ValidationError, TypeError) as exc:
            raise ConfigurationError(
                f"Failed to parse alert rules config '{path}': {exc}",
                details={"config_path": str(path)},
            ) from exc
