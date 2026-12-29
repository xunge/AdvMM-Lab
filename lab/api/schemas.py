from typing import Literal

from core.settings import (
    CORPORA,
    DEFENSES,
    JUDGES,
    METHODS,
)
from pydantic import BaseModel, Field, model_validator


class GenerationConfig(BaseModel):
    methods: list[str] = Field(min_length=1, max_length=len(METHODS))
    backbone: Literal["B16", "B32"] = "B32"
    alpha: float = Field(1, ge=0.1, le=16)
    decay: float = Field(1, ge=0, le=1)
    clusters: int = Field(6, ge=2, le=32)
    seed: int = Field(2023, ge=0, le=2147483647)

    @model_validator(mode="after")
    def validate_methods(self):
        if len(set(self.methods)) != len(self.methods) or not set(self.methods) <= set(METHODS):
            raise ValueError("不支持或重复的生成方法")
        if "AnyAttack-mini" in self.methods and self.backbone != "B32":
            raise ValueError("mini 权重仅适配 B/32")
        return self


class Config(GenerationConfig):
    source: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    target: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    eps: int = Field(16, ge=1, le=32)
    steps: int = Field(300, ge=1, le=300)
    judge_id: str = "qwen25"
    tokens: int = Field(12, ge=2, le=64)
    question: Literal["animal", "object", "english"] = "animal"
    src: str = ""
    tgt: str = ""

    @model_validator(mode="after")
    def valid(self):
        if (
            self.judge_id not in JUDGES
            or (self.question == "english" and not (self.source + self.target).isascii())
            or self.source.casefold() == self.target.casefold()
        ):
            raise ValueError("检查方法与类别")
        return self


class DemoBase(BaseModel, extra="forbid"):
    example: int = Field(ge=0, le=5)
    seed: int = Field(default=2023, ge=0, le=2147483647)


class CaptionDemo(DemoBase):
    direction: Literal["caption"]
    method: Literal["FOA-Attack", "AnyAttack", "IAU-FOA-2", "MPC-CLIP", "M-Attack", "MI-FGSM"]
    eps: int = Field(default=16, ge=1, le=32)
    steps: int = Field(default=20, ge=1, le=300)
    alpha: float = Field(default=1, ge=0.1, le=16)
    backbone: Literal["B16", "B32"] = "B32"
    decay: float = Field(default=1, ge=0, le=1)


class PromptDemo(DemoBase):
    direction: Literal["prompt"]
    steps: int = Field(default=25, ge=5, le=50)
    cfg: float = Field(default=7.5, ge=1, le=15)
    gap: int = Field(default=1, ge=1, le=3)
    selection: Literal["min", "max"] = "min"


class Review(BaseModel):
    method: str
    digest: str = Field(pattern="^[a-f0-9]{64}$")
    visibility: Literal["待复核", "不明显", "明显", "不确定"]


class Study(GenerationConfig):
    seed_origin: Literal[0, 1] = 1
    dataset: str = "cifar10"
    count: Literal[1, 10, 25, 50, 100] = 10
    judges: list[str] = Field(min_length=1, max_length=5)
    budgets: list[int] = Field(min_length=1, max_length=6)
    defenses: list[str] = Field(default_factory=list, max_length=len(DEFENSES))
    steps: int = Field(10, ge=1, le=300)

    @model_validator(mode="after")
    def validate_grid(self):
        if self.dataset not in CORPORA:
            raise ValueError("未知测试集")
        for items, options in [
            (self.judges, JUDGES),
            (self.budgets, range(1, 33)),
            (self.defenses, DEFENSES),
        ]:
            if len(set(items)) != len(items) or not set(items) <= set(options):
                raise ValueError("不支持或重复的参数")
        return self
