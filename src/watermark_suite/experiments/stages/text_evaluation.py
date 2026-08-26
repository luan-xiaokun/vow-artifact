from __future__ import annotations

import math
import statistics

import numpy as np

from ..adapters import (
    ResolutionContext,
    ResolvedStageDefinition,
    StageExecutionContext,
)
from ..errors import PlanValidationError
from ..identity import identity_for
from ..models import ArtifactRef, JsonObject, WorkItem, WorkResult
from ..openai_embedding import OpenAIEmbedder
from .common import artifact_records, batches, require, resolve_model


def _describe(values: list[float]) -> JsonObject:
    finite = [float(value) for value in values if math.isfinite(value)]
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(finite),
        "mean": statistics.mean(finite),
        "median": statistics.median(finite),
        "std": statistics.pstdev(finite),
        "min": min(finite),
        "max": max(finite),
    }


def _normalized(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.sum(_normalized(left) * _normalized(right), axis=1)


class TextEvaluationStageAdapter:
    kind = "text-evaluation"
    revision = "text-evaluation-v3"
    accepted_settings = {
        "metric_set",
        "embedding_provider",
        "embedding_model",
        "embedding_dimensions",
        "batch_size",
        "reference_field",
        "target_field",
        "device",
    }
    _required = accepted_settings - {
        "embedding_provider",
        "embedding_dimensions",
    }

    def resolve(
        self,
        settings: JsonObject,
        context: ResolutionContext,
    ) -> ResolvedStageDefinition:
        require(settings, self._required, kind=self.kind)
        metrics = settings["metric_set"]
        if metrics != ["similarity"]:
            raise PlanValidationError(
                "metric_set must be ['similarity']"
            )
        if settings["batch_size"] <= 0:
            raise PlanValidationError("batch_size must be positive")
        if settings["device"] not in {"auto", "cpu", "cuda"}:
            raise PlanValidationError("device must be auto, cpu, or cuda")
        if (
            not isinstance(settings["target_field"], str)
            or not settings["target_field"]
        ):
            raise PlanValidationError("target_field must be non-empty")
        if (
            not isinstance(settings["reference_field"], str)
            or not settings["reference_field"]
        ):
            raise PlanValidationError(
                "similarity requires a non-empty reference_field"
            )
        provider = settings.get("embedding_provider", "local")
        dimensions = settings.get("embedding_dimensions")
        if provider not in {"local", "openai"}:
            raise PlanValidationError(
                "embedding_provider must be local or openai"
            )
        if dimensions is not None and (
            not isinstance(dimensions, int)
            or isinstance(dimensions, bool)
            or dimensions <= 0
        ):
            raise PlanValidationError(
                "embedding_dimensions must be positive or null"
            )
        if provider == "local":
            if dimensions is not None:
                raise PlanValidationError(
                    "embedding_dimensions is only supported by openai"
                )
            model = resolve_model(
                settings["embedding_model"],
                models=context.models,
                repository=context.repository,
            )
        else:
            requested_model = settings["embedding_model"]
            if (
                not isinstance(requested_model, str)
                or not requested_model.strip()
            ):
                raise PlanValidationError(
                    "OpenAI embedding_model must be non-empty"
                )
            model = {
                "provider": "openai",
                "checkpoint": requested_model,
                "revision": "api",
            }
        semantic = {
            "metric_set": list(metrics),
            "embedding_provider": provider,
            "embedding_model": model,
            "embedding_dimensions": dimensions,
            "batch_size": settings["batch_size"],
            "reference_field": settings["reference_field"],
            "target_field": settings["target_field"],
        }
        return ResolvedStageDefinition(
            settings={
                **settings,
                "embedding_provider": provider,
                "embedding_model": model,
                "embedding_dimensions": dimensions,
            },
            semantic_settings=semantic,
            execution_settings={"device": settings["device"]},
            artifact_schema_revision="text-evaluation-v1",
            resource_key=(
                f"remote:openai-embedding:{model['checkpoint']}"
                if provider == "openai"
                else (
                    f"encoder:{model['checkpoint']}@{model['revision']}:"
                    f"{settings['device']}"
                )
            ),
        )

    def bind_inputs(
        self,
        definition: ResolvedStageDefinition,
        inputs: tuple[ArtifactRef, ...],
    ) -> ResolvedStageDefinition:
        if len(inputs) != 1:
            raise PlanValidationError(
                "text-evaluation requires exactly one source Artifact"
            )
        return definition

    def prepare(
        self,
        context: StageExecutionContext,
    ) -> "_TextEvaluationExecution":
        return _TextEvaluationExecution(context)


class _TextEvaluationExecution:
    def __init__(self, context: StageExecutionContext) -> None:
        self.context = context
        self.records = artifact_records(context.inputs[0])
        provider = context.semantic_settings["embedding_provider"]
        self.encoder = (
            context.runtime.encoder(
                context.semantic_settings["embedding_model"],
                device=context.execution_settings["device"],
            )
            if provider == "local"
            else None
        )
        self.openai_embedder = (
            OpenAIEmbedder() if provider == "openai" else None
        )

    def work_items(self) -> list[WorkItem]:
        result = []
        for ordinal, batch in enumerate(
            batches(
                self.records,
                self.context.semantic_settings["batch_size"],
            )
        ):
            sample_ids = tuple(record["sample_id"] for record in batch)
            result.append(
                WorkItem(
                    identity=identity_for(
                        {"ordinal": ordinal, "sample_ids": sample_ids},
                        prefix="batch",
                    ),
                    ordinal=ordinal,
                    sample_identities=sample_ids,
                    payload=batch,
                )
            )
        return result

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.openai_embedder is not None:
            model = self.context.semantic_settings["embedding_model"]
            return np.asarray(
                self.openai_embedder.embed_many(
                    texts,
                    model=model["checkpoint"],
                    dimensions=self.context.semantic_settings[
                        "embedding_dimensions"
                    ],
                ),
                dtype=float,
            )
        return np.asarray(
            self.encoder.encode(
                texts,
                batch_size=self.context.semantic_settings["batch_size"],
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=float,
        )

    def execute(self, item: WorkItem) -> WorkResult:
        semantic = self.context.semantic_settings
        fields = [semantic["target_field"], semantic["reference_field"]]
        missing = [
            record["sample_id"]
            for record in item.payload
            if any(field not in record for field in fields)
        ]
        if missing:
            raise PlanValidationError(
                f"source records lack text-evaluation fields: {missing[:5]}"
            )
        targets = [
            str(record[semantic["target_field"]]) for record in item.payload
        ]
        references = [
            str(record[semantic["reference_field"]])
            for record in item.payload
        ]
        similarities = _cosine(
            self._encode(references),
            self._encode(targets),
        ).tolist()
        records = []
        for source, target, similarity in zip(
            item.payload, targets, similarities
        ):
            records.append(
                {
                    "sample_id": source["sample_id"],
                    "source_artifact": self.context.inputs[0].identity.value,
                    "target_text": target,
                    "text_evaluation": {"cosine_similarity": similarity},
                }
            )
        return WorkResult(records=tuple(records))

    def summarize(self, records: list[JsonObject]) -> JsonObject:
        metrics = self.context.semantic_settings["metric_set"]
        summary: JsonObject = {
            "sample_num": len(records),
            "metric_set": metrics,
        }
        summary["similarity"] = _describe(
            [
                record["text_evaluation"]["cosine_similarity"]
                for record in records
            ]
        )
        return summary

    def close(self) -> None:
        pass
