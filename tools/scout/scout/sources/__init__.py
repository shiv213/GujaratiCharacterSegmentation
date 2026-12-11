from .base import Source
from .github import GitHubSource
from .huggingface import HuggingFaceSource
from .papers import ArxivSource, OpenAlexSource, SemanticScholarSource
from .repositories import (DataCiteSource, DataGovInSource, FigshareSource, KaggleSource, MendeleySource,
                           ZenodoSource)

REGISTRY: dict[str, type[Source]] = {
    s.name: s for s in (GitHubSource, HuggingFaceSource, ZenodoSource, FigshareSource, DataCiteSource,
                        KaggleSource, OpenAlexSource, SemanticScholarSource, ArxivSource, MendeleySource,
                        DataGovInSource)
}
DEFAULT_SOURCES = list(REGISTRY)

__all__ = ["REGISTRY", "DEFAULT_SOURCES", "Source"]
