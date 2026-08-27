"""
知识条目数据模型

定义博物馆知识库中四类实体的结构化字段，
每个类提供 to_chunk_text() 方法将结构化数据
转换为适合 Embedding 的自包含自然语言文本。
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MuseumInfo:
    """博物馆基本信息"""
    id: str
    type: str
    name: str
    full_name: str
    established: str
    new_building: str
    level: str
    address: str
    secondary_address: str
    total_area: str
    new_building_area: str
    architecture: str
    total_collections: str
    collection_highlights: str
    description: str
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        """生成博物馆总览的自包含文本"""
        return f"""【{self.name}】{self.full_name}，{self.level}。

基本信息：位于{self.address}，另有文明路馆区（{self.secondary_address}）。博物馆于{self.established}对外开放，{self.new_building}珠江新城新馆建成开放。建筑总面积{self.total_area}，新馆占地面积{self.new_building_area}。

建筑特色：{self.architecture}

馆藏规模：现有藏品{self.total_collections}。{self.collection_highlights}

展览概况：{self.description}"""

        if self.tags:
            text += f"\n标签：{'、'.join(self.tags)}。"
        return text

    def to_metadata(self) -> dict:
        return {"type": self.type, "name": self.name, "tags": ",".join(self.tags)}


@dataclass
class ExhibitionHall:
    """常设展厅"""
    id: str
    type: str
    name: str
    location: str
    area: str
    artifacts_count: str
    sections: List[dict] = field(default_factory=list)
    highlights: List[str] = field(default_factory=list)
    exhibition_methods: List[str] = field(default_factory=list)
    description: str = ""
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        """生成展厅介绍的自包含文本"""
        sections_text = ""
        for s in self.sections:
            sections_text += f"  · {s['name']}：{s['content']}\n"

        highlights_text = ""
        for h in self.highlights:
            highlights_text += f"  · {h}\n"

        area_info = f"展厅面积{self.area}，" if self.area else ""

        text = f"""【{self.name}】位于{self.location}。{area_info}共展出{self.artifacts_count}。

展厅分区：
{sections_text}
重点展品：
{highlights_text}
展览概要：{self.description}"""

        if self.exhibition_methods:
            text += f"\n展示手段：{'、'.join(self.exhibition_methods)}。"

        if self.tags:
            text += f"\n标签：{'、'.join(self.tags)}。"
        return text

    def to_metadata(self) -> dict:
        return {
            "type": self.type,
            "name": self.name,
            "location": self.location,
            "tags": ",".join(self.tags),
        }


@dataclass
class Artifact:
    """藏品/文物"""
    id: str
    type: str
    name: str
    category: str
    subcategory: str
    era: str
    dynasty: str
    material: str
    dimensions: str
    craftsmanship: str
    historical_significance: str
    cultural_story: str
    location: str
    fun_fact: str
    description: str
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        """生成文物的自包含知识文本（RAG 检索的主要文本）"""
        parts = [f"【{self.name}】"]

        # 基本信息行
        info_parts = []
        if self.era:
            info_parts.append(f"时代：{self.era}")
        if self.dynasty:
            info_parts.append(f"朝代：{self.dynasty}")
        if self.category:
            info_parts.append(f"类别：{self.category}")
        if self.subcategory:
            info_parts.append(f"子类：{self.subcategory}")
        if self.material:
            info_parts.append(f"材质：{self.material}")
        if self.dimensions:
            info_parts.append(f"尺寸：{self.dimensions}")
        parts.append("，".join(info_parts) + "。")

        # 详细描述
        if self.description:
            parts.append(f"\n{self.description}")

        # 工艺特色
        if self.craftsmanship:
            parts.append(f"\n工艺特色：{self.craftsmanship}")

        # 历史意义
        if self.historical_significance:
            parts.append(f"\n历史与文化价值：{self.historical_significance}")

        # 文化故事
        if self.cultural_story:
            parts.append(f"\n背景故事：{self.cultural_story}")

        # 趣味知识
        if self.fun_fact:
            parts.append(f"\n趣味知识：{self.fun_fact}")

        # 所在位置
        if self.location:
            parts.append(f"\n展出位置：{self.location}。")

        # 标签（嵌入到文本中以支持语义检索）
        if self.tags:
            parts.append(f"\n标签：{'、'.join(self.tags)}。")

        return "".join(parts)

    def to_metadata(self) -> dict:
        return {
            "type": self.type,
            "name": self.name,
            "category": self.category,
            "subcategory": self.subcategory,
            "era": self.era,
            "dynasty": self.dynasty,
            "material": self.material,
            "location": self.location,
            "tags": ",".join(self.tags),
        }


@dataclass
class VisitInfo:
    """参观实用信息"""
    id: str
    type: str
    museum_name: str
    hours: str
    ticket: str
    transportation: List[str] = field(default_factory=list)
    audio_guide: str = ""
    facilities: List[str] = field(default_factory=list)
    tips: List[str] = field(default_factory=list)
    official_website: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        """生成参观信息的 FAQ 风格文本"""
        transport_text = "\n".join(f"  · {t}" for t in self.transportation)
        facilities_text = "、".join(self.facilities)
        tips_text = "\n".join(f"  · {t}" for t in self.tips)

        text = f"""【{self.museum_name}——参观须知】

开放时间：{self.hours}

门票政策：{self.ticket}

交通方式：
{transport_text}

导览服务：{self.audio_guide}

服务设施：{facilities_text}

温馨提示：
{tips_text}

官网：{self.official_website}

概述：{self.description}"""

        if self.tags:
            text += f"\n标签：{'、'.join(self.tags)}。"
        return text

    def to_metadata(self) -> dict:
        return {"type": self.type, "museum_name": self.museum_name, "tags": ",".join(self.tags)}


@dataclass
class Person:
    """历史人物"""
    id: str
    type: str
    name: str
    alias: str
    era: str
    dynasty: str
    birth_death: str
    native_place: str
    identity: str
    achievements: str
    relation_to_museum: str
    life_story: str
    fun_fact: str
    description: str
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        parts = [f"【{self.name}】"]
        info = []
        if self.alias:
            info.append(f"又名：{self.alias}")
        if self.era:
            info.append(f"时代：{self.era}")
        if self.dynasty:
            info.append(f"朝代：{self.dynasty}")
        if self.birth_death:
            info.append(f"生卒：{self.birth_death}")
        if self.native_place:
            info.append(f"籍贯：{self.native_place}")
        if self.identity:
            info.append(f"身份：{self.identity}")
        parts.append("，".join(info) + "。")

        if self.achievements:
            parts.append(f"\n主要成就：{self.achievements}")
        if self.relation_to_museum:
            parts.append(f"\n与广东省博物馆的关联：{self.relation_to_museum}")
        if self.life_story:
            parts.append(f"\n生平故事：{self.life_story}")
        if self.description:
            parts.append(f"\n概述：{self.description}")
        if self.fun_fact:
            parts.append(f"\n趣闻：{self.fun_fact}")

        if self.tags:
            parts.append(f"\n标签：{'、'.join(self.tags)}。")

        return "".join(parts)

    def to_metadata(self) -> dict:
        return {
            "type": self.type,
            "name": self.name,
            "era": self.era,
            "dynasty": self.dynasty,
            "identity": self.identity,
            "tags": ",".join(self.tags),
        }


@dataclass
class CraftTechnique:
    """工艺技法"""
    id: str
    type: str
    name: str
    category: str
    origin_era: str
    origin_place: str
    intangible_heritage: str
    process_steps: List[str] = field(default_factory=list)
    key_features: List[str] = field(default_factory=list)
    representative_works: List[str] = field(default_factory=list)
    inheritance: str = ""
    cultural_significance: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        parts = [f"【{self.name}】"]

        info = []
        if self.category:
            info.append(f"工艺类别：{self.category}")
        if self.origin_era:
            info.append(f"起源时期：{self.origin_era}")
        if self.origin_place:
            info.append(f"发源地：{self.origin_place}")
        if self.intangible_heritage:
            info.append(f"非遗认定：{self.intangible_heritage}")
        parts.append("，".join(info) + "。")

        if self.description:
            parts.append(f"\n概述：{self.description}")

        if self.key_features:
            parts.append("\n核心特点：")
            for f in self.key_features:
                parts.append(f"  · {f}")

        if self.process_steps:
            parts.append("\n制作流程：")
            for i, step in enumerate(self.process_steps, 1):
                parts.append(f"  {i}. {step}")

        if self.representative_works:
            parts.append("\n代表作品：")
            for w in self.representative_works:
                parts.append(f"  · {w}")

        if self.inheritance:
            parts.append(f"\n传承现状：{self.inheritance}")

        if self.cultural_significance:
            parts.append(f"\n文化价值：{self.cultural_significance}")

        if self.tags:
            parts.append(f"\n标签：{'、'.join(self.tags)}。")

        return "".join(parts)

    def to_metadata(self) -> dict:
        return {
            "type": self.type,
            "name": self.name,
            "category": self.category,
            "origin_era": self.origin_era,
            "origin_place": self.origin_place,
            "tags": ",".join(self.tags),
        }


@dataclass
class MuseumService:
    """博物馆服务板块（临展、教育、数字展厅、文创等）"""
    id: str
    type: str
    name: str
    category: str
    content: str
    highlights: List[str] = field(default_factory=list)
    description: str = ""
    tags: List[str] = field(default_factory=list)

    def to_chunk_text(self) -> str:
        parts = [f"【{self.name}】类别：{self.category}。"]
        if self.description:
            parts.append(f"\n{self.description}")
        if self.content:
            parts.append(f"\n{self.content}")
        if self.highlights:
            parts.append("\n亮点：")
            for h in self.highlights:
                parts.append(f"  · {h}")
        if self.tags:
            parts.append(f"\n标签：{'、'.join(self.tags)}。")
        return "".join(parts)

    def to_metadata(self) -> dict:
        return {
            "type": self.type,
            "name": self.name,
            "category": self.category,
            "tags": ",".join(self.tags),
        }
