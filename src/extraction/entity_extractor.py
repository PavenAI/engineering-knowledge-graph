"""LLM-based entity and relationship extraction using Vertex AI Gemini."""

import json
import logging
from typing import Optional

from pydantic import BaseModel

from src.config import settings
from src.ingestion.text_chunker import Chunk

logger = logging.getLogger(__name__)

ENTITY_TYPES = [
    "concept",
    "experiment",
    "device",
    "parameter",
    "equation",
    "research_paper",
    "author",
    # Fusion engineering domain types
    "optimization_approach",   # quasi-isodynamic, quasi-axisymmetric, etc.
    "computational_tool",      # VMEC, DKES, STELLOPT, FIELDOPT, etc.
    "material",                # REBCO, NbTi, Nb3Sn, permanent magnets
    "design_metric",           # effective ripple, bootstrap current fraction, etc.
]

RELATIONSHIP_TYPES = [
    "tests",
    "improves",
    "depends_on",
    "derived_from",
    "related_to",
    "uses",
    "improved_by",
    "measures",
    "describes",
    "authored_by",
    # Fusion engineering domain relationships
    "optimizes_for",           # VMEC optimizes_for neoclassical transport
    "enables",                 # HTS enables compact stellarators
    "constrains",              # neutron irradiation constrains material choice
    "trades_off_against",      # cost trades_off_against field strength
    "computes",                # DKES computes neoclassical transport coefficients
    "validates",               # W7-X validates quasi-isodynamic optimization
]

ENTITY_ALIASES = {
    "w7-x": "wendelstein 7-x",
    "w7x": "wendelstein 7-x",
    "w 7-x": "wendelstein 7-x",
    "wendelstein": "wendelstein 7-x",
    "wendelstein7-x": "wendelstein 7-x",
    "qi": "quasi-isodynamic",
    "qa": "quasi-axisymmetric",
    "qs": "quasi-symmetric",
    "hts": "high-temperature superconductor",
    "lts": "low-temperature superconductor",
    "ecrh": "electron cyclotron resonance heating",
    "nbi": "neutral beam injection",
    "icrh": "ion cyclotron resonance heating",
    "mhd": "magnetohydrodynamics",
}


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name using the alias map."""
    normalized = name.lower().strip()
    return ENTITY_ALIASES.get(normalized, normalized)


EXTRACTION_PROMPT = """You are a knowledge extraction system specialized in fusion energy,
plasma physics, and stellarator engineering. Analyze the following text and extract
structured knowledge as JSON.

Extract:
1. **Entities** with types: {entity_types}
2. **Relationships** between entities with types: {relationship_types}

Domain guidance:
- Stellarator devices (e.g., W7-X, HSX, NCSX) should be type "device"
- Optimization approaches (e.g., quasi-isodynamic, quasi-axisymmetric) should be type "optimization_approach"
- Computational codes (e.g., VMEC, DKES, STELLOPT, FIELDOPT) should be type "computational_tool"
- Superconductor materials (e.g., REBCO, NbTi, Nb3Sn) and permanent magnets should be type "material"
- Performance metrics (e.g., effective ripple, bootstrap current fraction) should be type "design_metric"
- Physical quantities (e.g., magnetic field strength, plasma beta) should be type "parameter"

Rules:
- Entity names should be lowercase and concise
- Each relationship must reference entities that exist in your entity list
- Assign a confidence score (0.0-1.0) to each entity and relationship
- Prefer specific types (optimization_approach, computational_tool) over generic ones (concept)
- Only extract entities that are DIRECTLY mentioned in the text, not inferred
- Return ONLY valid JSON, no markdown formatting

Output format:
{{
  "entities": [
    {{"type": "optimization_approach", "name": "quasi-isodynamic", "confidence": 0.95}},
    {{"type": "device", "name": "wendelstein 7-x", "confidence": 0.99}}
  ],
  "relationships": [
    {{"source": "wendelstein 7-x", "relation": "validates", "target": "quasi-isodynamic", "confidence": 0.9}}
  ]
}}

Text to analyze:
---
{text}
---

Extract entities and relationships as JSON:"""


class Entity(BaseModel):
    """A knowledge graph entity."""

    type: str
    name: str
    confidence: float = 1.0


class Relationship(BaseModel):
    """A knowledge graph relationship."""

    source: str
    relation: str
    target: str
    confidence: float = 1.0


class ExtractionResult(BaseModel):
    """Result of entity/relationship extraction from a single chunk."""

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    source_chunk_id: str = ""

    def filter_by_confidence(self, min_confidence: float = 0.5) -> "ExtractionResult":
        """Return a new result with only high-confidence extractions."""
        return ExtractionResult(
            entities=[e for e in self.entities if e.confidence >= min_confidence],
            relationships=[r for r in self.relationships if r.confidence >= min_confidence],
            source_chunk_id=self.source_chunk_id,
        )


class EntityExtractor:
    """Extracts entities and relationships from text using an LLM."""

    def __init__(self):
        self._model = None

        if settings.use_vertex_ai:
            self._init_vertex_ai()
        else:
            logger.info("Running in local/mock mode (USE_VERTEX_AI=false)")

    def _init_vertex_ai(self):
        """Initialize the Vertex AI Gemini model."""
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel

            vertexai.init(
                project=settings.gcp_project_id,
                location=settings.gcp_region,
            )
            self._model = GenerativeModel(settings.vertex_llm_model)
            logger.info(f"Vertex AI initialized with model: {settings.vertex_llm_model}")
        except Exception as e:
            logger.warning(f"Failed to initialize Vertex AI: {e}. Using mock mode.")
            self._model = None

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """Extract entities and relationships from a text chunk.

        Args:
            chunk: The text chunk to analyze.

        Returns:
            ExtractionResult with extracted entities and relationships.
        """
        prompt = EXTRACTION_PROMPT.format(
            entity_types=", ".join(ENTITY_TYPES),
            relationship_types=", ".join(RELATIONSHIP_TYPES),
            text=chunk.text,
        )

        if settings.use_vertex_ai and self._model:
            return self._extract_with_vertex(prompt, chunk.chunk_id)
        else:
            return self._extract_mock(chunk)

    def _extract_with_vertex(
        self, prompt: str, chunk_id: str
    ) -> ExtractionResult:
        """Call Vertex AI Gemini for extraction."""
        try:
            response = self._model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.1,
                    "max_output_tokens": 2048,
                },
            )

            raw_text = response.text.strip()
            # Strip markdown code fences if present
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[1]
                if raw_text.endswith("```"):
                    raw_text = raw_text[:-3]
                raw_text = raw_text.strip()

            data = json.loads(raw_text)
            return ExtractionResult(
                entities=[
                    Entity(
                        type=e.get("type", "concept"),
                        name=normalize_entity_name(e.get("name", "")),
                        confidence=e.get("confidence", 1.0),
                    )
                    for e in data.get("entities", [])
                ],
                relationships=[
                    Relationship(
                        source=normalize_entity_name(r.get("source", "")),
                        relation=r.get("relation", "related_to"),
                        target=normalize_entity_name(r.get("target", "")),
                        confidence=r.get("confidence", 1.0),
                    )
                    for r in data.get("relationships", [])
                ],
                source_chunk_id=chunk_id,
            )

        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error from LLM response: {e}")
            return ExtractionResult(source_chunk_id=chunk_id)
        except Exception as e:
            logger.error(f"Vertex AI extraction failed: {e}")
            return ExtractionResult(source_chunk_id=chunk_id)

    def _extract_mock(self, chunk: Chunk) -> ExtractionResult:
        """Simple keyword-based extraction for local development without LLM.

        Scans for known fusion/physics terms to produce a plausible graph.
        """
        text = chunk.text.lower()

        known_entities = {
            "concept": [
                "plasma confinement", "magnetic confinement", "energy transport",
                "plasma stability", "fusion energy", "plasma equilibrium",
                "neoclassical transport", "turbulence", "bootstrap current",
                "magnetic field optimization", "mhd stability",
                "ballooning modes", "interchange modes", "kink modes",
                "tearing modes", "magnetic well", "shafranov shift",
                "power exhaust", "impurity screening", "detached divertor",
                "alpha particle heating", "lawson criterion", "burning plasma",
                "electron cyclotron resonance heating", "neutral beam injection",
                "ion cyclotron resonance heating", "quench protection",
                "superconducting magnets",
            ],
            "device": [
                "stellarator", "tokamak", "wendelstein 7-x", "w7-x",
                "iter", "heliotron", "helias",
                "island divertor", "gyrotron",
            ],
            "parameter": [
                "magnetic field strength", "rotational transform", "plasma beta",
                "aspect ratio", "plasma density", "temperature",
                "electron density", "ion temperature", "confinement time",
                "energy confinement", "plasma pressure",
                "heat flux", "neutron irradiation",
            ],
            "experiment": [
                "high-performance plasma experiment", "confinement experiment",
                "optimization experiment", "magnetic configuration study",
                "detached divertor operation", "long-pulse demonstration",
                "high-beta experiment",
            ],
            "equation": [
                "grad-shafranov equation", "vlasov equation",
                "maxwell equations", "drift kinetic equation",
            ],
            "optimization_approach": [
                "quasi-isodynamic", "quasi-isodynamicity", "quasi-axisymmetric",
                "quasi-helical symmetry", "quasi-symmetry",
                "neoclassical optimization", "bootstrap current minimization",
                "turbulent transport optimization",
            ],
            "computational_tool": [
                "vmec", "dkes", "cas3d", "fieldopt", "stellopt",
                "gene", "cobravmec",
            ],
            "material": [
                "rebco", "nbti", "nb3sn", "high-temperature superconductor",
                "permanent magnets", "copper coils",
            ],
            "design_metric": [
                "effective ripple", "bootstrap current fraction",
                "alpha particle confinement", "magnetic well depth",
                "coil complexity",
            ],
        }

        entities = []
        found_names = set()
        for entity_type, names in known_entities.items():
            for name in names:
                if name in text:
                    canonical = normalize_entity_name(name)
                    if canonical not in found_names:
                        entities.append(Entity(type=entity_type, name=canonical))
                        found_names.add(canonical)

        # Generate relationships between found entities
        relationships = []
        entity_names = [e.name for e in entities]

        relationship_patterns = [
            ("stellarator", "uses", "magnetic confinement"),
            ("stellarator", "uses", "magnetic field strength"),
            ("tokamak", "uses", "magnetic confinement"),
            ("plasma confinement", "depends_on", "magnetic field strength"),
            ("plasma confinement", "related_to", "energy transport"),
            ("plasma stability", "depends_on", "magnetic field strength"),
            ("wendelstein 7-x", "tests", "plasma confinement"),
            ("wendelstein 7-x", "related_to", "stellarator"),
            ("wendelstein 7-x", "uses", "island divertor"),
            ("wendelstein 7-x", "uses", "superconducting magnets"),
            ("wendelstein 7-x", "uses", "electron cyclotron resonance heating"),
            ("w7-x", "related_to", "stellarator"),
            ("magnetic field optimization", "improves", "plasma confinement"),
            ("bootstrap current", "related_to", "neoclassical transport"),
            ("plasma beta", "related_to", "plasma pressure"),
            ("plasma beta", "related_to", "mhd stability"),
            ("turbulence", "related_to", "energy transport"),
            ("energy confinement", "depends_on", "plasma confinement"),
            ("mhd stability", "related_to", "plasma stability"),
            ("mhd stability", "depends_on", "magnetic well"),
            ("ballooning modes", "related_to", "mhd stability"),
            ("interchange modes", "related_to", "mhd stability"),
            ("kink modes", "related_to", "mhd stability"),
            ("tearing modes", "related_to", "mhd stability"),
            ("magnetic well", "improves", "plasma stability"),
            ("shafranov shift", "depends_on", "plasma beta"),
            ("iter", "tests", "fusion energy"),
            ("iter", "uses", "neutral beam injection"),
            ("helias", "related_to", "stellarator"),
            ("helias", "uses", "high-temperature superconductor"),
            ("island divertor", "related_to", "power exhaust"),
            ("island divertor", "related_to", "impurity screening"),
            ("detached divertor", "improves", "power exhaust"),
            ("electron cyclotron resonance heating", "uses", "gyrotron"),
            ("neutral beam injection", "related_to", "alpha particle heating"),
            ("alpha particle heating", "related_to", "burning plasma"),
            ("burning plasma", "depends_on", "lawson criterion"),
            ("superconducting magnets", "uses", "magnetic field strength"),
            ("high-temperature superconductor", "improves", "superconducting magnets"),
            ("quasi-isodynamicity", "improves", "neoclassical transport"),
            ("quasi-symmetry", "improves", "plasma confinement"),
            ("heat flux", "related_to", "power exhaust"),
            # Proxima-relevant relationships
            ("quasi-isodynamic", "optimizes_for", "neoclassical transport"),
            ("vmec", "computes", "plasma equilibrium"),
            ("dkes", "computes", "neoclassical transport"),
            ("cas3d", "computes", "mhd stability"),
            ("fieldopt", "optimizes_for", "magnetic field optimization"),
            ("stellopt", "optimizes_for", "stellarator"),
            ("rebco", "enables", "high-temperature superconductor"),
            ("permanent magnets", "enables", "stellarator"),
            ("permanent magnets", "trades_off_against", "superconducting magnets"),
            ("nb3sn", "related_to", "superconducting magnets"),
            ("nbti", "related_to", "superconducting magnets"),
            ("effective ripple", "measures", "neoclassical transport"),
            ("wendelstein 7-x", "validates", "quasi-isodynamic"),
            ("bootstrap current minimization", "improves", "plasma confinement"),
            ("coil complexity", "constrains", "stellarator"),
            ("alpha particle confinement", "depends_on", "quasi-isodynamic"),
        ]

        for source, relation, target in relationship_patterns:
            if source in entity_names and target in entity_names:
                relationships.append(
                    Relationship(source=source, relation=relation, target=target)
                )

        return ExtractionResult(
            entities=entities,
            relationships=relationships,
            source_chunk_id=chunk.chunk_id,
        )

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """Extract entities and relationships from multiple chunks.

        Args:
            chunks: List of text chunks to process.

        Returns:
            List of ExtractionResult objects.
        """
        results = []
        for i, chunk in enumerate(chunks):
            logger.info(f"Extracting from chunk {i + 1}/{len(chunks)}")
            result = self.extract(chunk)
            results.append(result)
            logger.info(
                f"  Found {len(result.entities)} entities, "
                f"{len(result.relationships)} relationships"
            )
        return results


def merge_extraction_results(results: list[ExtractionResult]) -> ExtractionResult:
    """Merge multiple extraction results, deduplicating entities.

    Args:
        results: List of ExtractionResult objects to merge.

    Returns:
        A single merged ExtractionResult.
    """
    seen_entities = set()
    merged_entities = []
    merged_relationships = []

    for result in results:
        for entity in result.entities:
            key = (entity.type, normalize_entity_name(entity.name))
            if key not in seen_entities:
                seen_entities.add(key)
                merged_entities.append(entity)

        for rel in result.relationships:
            merged_relationships.append(rel)

    return ExtractionResult(
        entities=merged_entities,
        relationships=merged_relationships,
    )
