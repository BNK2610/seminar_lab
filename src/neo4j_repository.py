from __future__ import annotations

import re
from typing import Any, Iterable

from neo4j import GraphDatabase, Driver

from src.config import Settings
from src.schema import KGEdge, KGNode


_SAFE_NAME = re.compile(r"[^A-Za-z0-9_]")


def safe_label(value: str) -> str:
    cleaned = _SAFE_NAME.sub("_", value.strip())
    if not cleaned:
        raise ValueError("Neo4j label/type cannot be empty")
    if cleaned[0].isdigit():
        cleaned = f"N_{cleaned}"
    return cleaned


def relation_type(value: str) -> str:
    return safe_label(value).upper()


class Neo4jRepository:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.driver: Driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )

    def close(self) -> None:
        self.driver.close()

    def verify(self) -> None:
        self.driver.verify_connectivity()

    def get_node(self, node_id: str) -> KGNode | None:
        query = """
        MATCH (n {id: $node_id})
        RETURN n, labels(n) AS labels
        LIMIT 1
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            record = session.run(query, node_id=node_id).single()
        if not record:
            return None
        return _record_to_node(record["n"], record["labels"])

    def list_nodes_by_type(self, node_type: str) -> list[KGNode]:
        label = safe_label(node_type)
        query = f"""
        MATCH (n:{label})
        RETURN n, labels(n) AS labels
        ORDER BY coalesce(n.semester, 99), n.name
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            records = list(session.run(query))
        return [_record_to_node(record["n"], record["labels"]) for record in records]

    def get_many_nodes(self, node_ids: Iterable[str]) -> list[KGNode]:
        ids = list(node_ids)
        if not ids:
            return []
        query = """
        MATCH (n)
        WHERE n.id IN $ids
        RETURN n, labels(n) AS labels
        ORDER BY coalesce(n.semester, 99), n.name
        """
        with self.driver.session(database=self.settings.neo4j_database) as session:
            records = list(session.run(query, ids=ids))
        return [_record_to_node(record["n"], record["labels"]) for record in records]

    def get_related_edges(
        self,
        node_id: str,
        relations: list[str] | None = None,
        direction: str = "both",
        limit: int = 80,
    ) -> list[KGEdge]:
        relation_types = [relation_type(r) for r in relations] if relations else []
        relation_filter = "AND type(r) IN $relation_types" if relation_types else ""
        if direction == "out":
            pattern = "(source {id: $node_id})-[r]->(target)"
        elif direction == "in":
            pattern = "(source)-[r]->(target {id: $node_id})"
        else:
            pattern = "(a {id: $node_id})-[r]-(b)"
            query = f"""
            MATCH {pattern}
            WITH a, b, r,
                 CASE WHEN startNode(r) = a THEN a ELSE b END AS source,
                 CASE WHEN startNode(r) = a THEN b ELSE a END AS target
            WHERE 1 = 1 {relation_filter}
            RETURN source, target, r, labels(target) AS target_labels
            ORDER BY type(r), target.name
            LIMIT $limit
            """
            return self._run_edge_query(query, node_id, relation_types, limit)

        query = f"""
        MATCH {pattern}
        WHERE 1 = 1 {relation_filter}
        RETURN source, target, r, labels(target) AS target_labels
        ORDER BY type(r), target.name
        LIMIT $limit
        """
        return self._run_edge_query(query, node_id, relation_types, limit)

    def _run_edge_query(
        self,
        query: str,
        node_id: str,
        relation_types: list[str],
        limit: int,
    ) -> list[KGEdge]:
        with self.driver.session(database=self.settings.neo4j_database) as session:
            records = list(
                session.run(
                    query,
                    node_id=node_id,
                    relation_types=relation_types,
                    limit=limit,
                )
            )
        return [_record_to_edge(record) for record in records]


def _node_type(labels: list[str], props: dict[str, Any]) -> str:
    explicit = props.get("type")
    if explicit:
        return str(explicit)
    ignored = {"KGNode"}
    useful = [label for label in labels if label not in ignored]
    return useful[0] if useful else "Unknown"


def _record_to_node(node: Any, labels: list[str]) -> KGNode:
    props = dict(node)
    return KGNode(
        id=str(props.get("id", "")),
        type=_node_type(labels, props),
        name=str(props.get("name", props.get("id", ""))),
        properties=props,
    )


def _record_to_edge(record: Any) -> KGEdge:
    source = dict(record["source"])
    target = dict(record["target"])
    rel = record["r"]
    rel_props = dict(rel)
    return KGEdge(
        source=str(source.get("id", "")),
        relation=rel.type.lower(),
        target=str(target.get("id", "")),
        source_name=str(source.get("name", source.get("id", ""))),
        target_name=str(target.get("name", target.get("id", ""))),
        target_type=_node_type(record["target_labels"], target),
        properties=rel_props,
    )
