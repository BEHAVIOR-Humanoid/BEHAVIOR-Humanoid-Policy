def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError(f"{path}: the launcher Python needs PyYAML to read this file") from exc

    class UniqueKeysLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            mapping = super().construct_mapping(node, deep=deep)
            if len(mapping) != len(node.value):
                raise yaml.YAMLError(f"duplicate key in mapping at {node.start_mark}")
            return mapping

    text = path.read_text(encoding="utf-8")
    try:
        return yaml.load(text, Loader=UniqueKeysLoader)
    except (yaml.YAMLError, ValueError, LookupError, AttributeError) as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
