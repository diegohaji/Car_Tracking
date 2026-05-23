import yaml
from dataclasses import dataclass, field
from typing import Optional, Any


def _from_dict(cls, data: dict) -> Any:
    if data is None:
        return cls()
    field_types = {}
    for f in cls.__dataclass_fields__.values():
        field_types[f.name] = f.type
    kwargs = {}
    for key, value in data.items():
        if key in field_types:
            ftype = field_types[key]
            if hasattr(ftype, "__origin__") and ftype.__origin__ is list:
                kwargs[key] = value
            elif isinstance(value, dict) and hasattr(ftype, "__dataclass_fields__"):
                kwargs[key] = _from_dict(ftype, value)
            else:
                kwargs[key] = value
    return cls(**kwargs)


@dataclass
class VideoConfig:
    path: str = ""
    skip: int = 1
    resize: Optional[int] = None


@dataclass
class ModelConfig:
    path: str = ""
    device: str = "auto"
    input_size: int = 512
    classes: list = field(default_factory=lambda: ["car"])


@dataclass
class OutputConfig:
    dir: str = "data/outputs"
    format: str = "mp4"
    log: bool = True


@dataclass
class PipelineConfig:
    on_error: str = "abort"


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def load_config(path: str = "configs/default.yaml") -> AppConfig:
    with open(path) as f:
        data = yaml.safe_load(f)
    return _from_dict(AppConfig, data)


def save_config(config: AppConfig, path: str) -> None:
    import dataclasses
    with open(path, "w") as f:
        yaml.dump(dataclasses.asdict(config), f, default_flow_style=False)
