"""Persistent molecule JSON storage with exact lookup and cosine similarity.

Install: pip install chromadb
"""

import copy
import hashlib
import json

import numpy as np
from typing import Any

import chromadb


class MoleculeDatabase:
    def __init__(self, path: str = "./molecule_db"):
        client = chromadb.PersistentClient(path=path)
        self.collection = client.get_or_create_collection(
            name="molecules", configuration={"hnsw": {"space": "cosine"}}
        )

    @staticmethod
    def _key(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Molecule name must be a nonempty string")
        return name.strip().casefold()

    @staticmethod
    def _id(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _object(data: dict | str) -> dict:
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, dict):
            raise ValueError("Data must be a JSON object or dictionary")
        if not isinstance(data.get("molecule"), dict):
            raise ValueError("Data must contain molecule.name")
        MoleculeDatabase._key(data["molecule"].get("name"))
        # Reject non-JSON Python objects / NaN before touching stored data.
        json.dumps(data, allow_nan=False)
        return data

    @staticmethod
    def _fields(value: Any, path: str = ""):
        """Yield each leaf with its JSON Pointer path."""
        if isinstance(value, dict):
            if not value:
                yield path, {}
            for key, child in value.items():
                part = key.replace("~", "~0").replace("/", "~1")
                yield from MoleculeDatabase._fields(child, path + "/" + part)
        elif isinstance(value, list):
            if not value:
                yield path, []
            for index, child in enumerate(value):
                yield from MoleculeDatabase._fields(child, path + "/" + str(index))
        else:
            yield path, value

    def store(self, data: dict | str) -> None:
        """Store complete JSON; replace any previous entry with this name."""
        data = self._object(data)
        name = data["molecule"]["name"]
        key = self._key(name)
        molecule_id = self._id(key)
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False)

        ids = ["record:" + molecule_id]
        docs = [raw]
        metas = [{"molecule_key": molecule_id, "kind": "record", "name": name}]
        for path, value in self._fields(data):
            ids.append("field:" + self._id(key + "\0" + path))
            docs.append(
                f"Field: {path}\n"
                f"Value: {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
            )
            metas.append({"molecule_key": molecule_id, "kind": "field", "path": path, "name": name})

        old = self.collection.get(where={"molecule_key": molecule_id})
        if old["ids"]:
            self.collection.delete(ids=old["ids"])
        for start in range(0, len(ids), 100):
            self.collection.upsert(
                ids=ids[start:start + 100],
                documents=docs[start:start + 100],
                metadatas=metas[start:start + 100],
            )

    def _get(self, name: str) -> dict | None:
        """Retrieve a molecule by its exact, case-insensitive name."""
        record_id = "record:" + self._id(self._key(name))
        result = self.collection.get(ids=[record_id], include=["documents"])
        return json.loads(result["documents"][0]) if result["ids"] else None

    def search(self, name: str, parameters: list[str] | None = None) -> dict | None:
        """Retrieve the entire molecule or only specified properties."""
        record = self._get(name)
        if record is None or parameters is None:
            return record
        if (not isinstance(parameters, list) or not parameters or
                any(not isinstance(p, str) or not p for p in parameters) or
                len(set(parameters)) != len(parameters)):
            raise ValueError("parameters must be a nonempty list of distinct property names")
        properties = record.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("Molecule properties must be an object")
        missing = [p for p in parameters if p not in properties]
        if missing:
            raise ValueError(f"Molecule lacks properties: {missing}")
        return {
            "molecule": copy.deepcopy(record["molecule"]),
            "properties": {p: copy.deepcopy(properties[p]) for p in parameters},
        }

    def search_similar(self, name: str, parameters: list[str] | None = None,
                       limit: int = 5) -> list[dict]:
        """Rank other molecules by cosine similarity of selected properties.

        parameters=None compares all properties of the reference molecule.
        Each property uses its leaf-field embeddings (values, units, etc.).
        Missing properties in candidate molecules contribute zero similarity.
        """
        reference = self._get(name)
        if reference is None:
            raise KeyError(f"Molecule not found: {name}")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        properties = reference.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("Molecule properties must be an object")
        selected = list(properties) if parameters is None else parameters
        if (not isinstance(selected, list) or not selected or
                any(not isinstance(p, str) or not p for p in selected) or
                len(set(selected)) != len(selected)):
            raise ValueError("parameters must be a nonempty list of distinct property names")
        missing = [p for p in selected if p not in properties]
        if missing:
            raise ValueError(f"Reference molecule lacks properties: {missing}")

        # Chroma stores one embedding per JSON leaf field. Compare identical
        # property paths, never molecule names, evidence, or unrelated fields.
        fields = self.collection.get(
            where={"kind": "field"}, include=["metadatas", "embeddings"]
        )
        vectors: dict[str, dict[str, np.ndarray]] = {}
        for meta, emb in zip(fields["metadatas"], fields["embeddings"]):
            path = meta["path"]
            if not path.startswith("/properties/"):
                continue
            segments = path.split("/")
            prop = segments[2].replace("~1", "/").replace("~0", "~")
            if prop in selected:
                vectors.setdefault(meta["molecule_key"], {})[path] = np.asarray(emb)

        source_id = self._id(self._key(name))
        source = vectors.get(source_id, {})
        source_paths = {p: v for p, v in source.items()
                        if p.split("/")[2].replace("~1", "/").replace("~0", "~") in selected}
        if not source_paths:
            return []

        # Concatenating same-position field embeddings, with zero blocks when
        # a candidate lacks a field, gives a single cosine score per molecule.
        source_norm_sq = sum(float(np.dot(v, v)) for v in source_paths.values())
        results = []
        records = self.collection.get(where={"kind": "record"}, include=["metadatas", "documents"])
        for meta, raw in zip(records["metadatas"], records["documents"]):
            key = meta["molecule_key"]
            if key == source_id:
                continue
            other = vectors.get(key, {})
            dot = sum(float(np.dot(v, other[path])) for path, v in source_paths.items()
                      if path in other)
            other_norm_sq = sum(float(np.dot(other[path], other[path]))
                                for path in source_paths if path in other)
            score = dot / (source_norm_sq * other_norm_sq) ** 0.5 if other_norm_sq else 0.0
            results.append({"molecule_name": meta["name"],
                            "cosine_similarity": float(score),
                            "molecule": json.loads(raw)})
        results.sort(key=lambda item: item["cosine_similarity"], reverse=True)
        return results[:limit]

    @staticmethod
    def _merge(target: dict, changes: dict) -> None:
        """Recursively merge JSON objects; replace scalars and lists as given."""
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                MoleculeDatabase._merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    def update(self, name: str, data: dict | str, replace: bool = False) -> None:
        """Merge fields from JSON, or replace the whole molecule if requested.

        update("Ethanol", {"properties": {"molecular_mass": {"value": 46.08}}})
        update("Ethanol", complete_record, replace=True)
        """
        current = self._get(name)
        if current is None:
            raise KeyError(f"Molecule not found: {name}")
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, dict):
            raise ValueError("Update data must be a JSON object")
        if replace:
            updated = self._object(data)
        else:
            updated = copy.deepcopy(current)
            self._merge(updated, data)
        if self._key(updated["molecule"]["name"]) != self._key(name):
            raise ValueError("Cannot rename a molecule using update")
        self.store(updated)
