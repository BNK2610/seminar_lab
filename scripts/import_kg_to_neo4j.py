from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neo4j import GraphDatabase

from src.config import get_settings
from src.json_loader import load_json
from src.neo4j_repository import relation_type, safe_label


def import_kg(kg_path: Path, clear: bool = False) -> None:
    settings = get_settings()
    kg = load_json(kg_path)

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )
    try:
        with driver.session(database=settings.neo4j_database) as session:
            if clear:
                session.run("MATCH (n) DETACH DELETE n")
            session.run("CREATE CONSTRAINT kg_node_id IF NOT EXISTS FOR (n:KGNode) REQUIRE n.id IS UNIQUE")

            for node in kg["nodes"]:
                node_type = safe_label(node["type"])
                props = dict(node)
                props["type"] = node["type"]
                session.run(
                    f"""
                    MERGE (n:KGNode:{node_type} {{id: $id}})
                    SET n += $props
                    """,
                    id=node["id"],
                    props=props,
                )

            for edge in kg["edges"]:
                rel_type = relation_type(edge["relation"])
                props = edge_properties(edge)
                session.run(
                    f"""
                    MATCH (source:KGNode {{id: $source_id}})
                    MATCH (target:KGNode {{id: $target_id}})
                    MERGE (source)-[r:{rel_type}]->(target)
                    SET r += $props
                    """,
                    source_id=edge["source"],
                    target_id=edge["target"],
                    props=props,
                )
    finally:
        driver.close()


def edge_properties(edge: dict[str, Any]) -> dict[str, Any]:
    props = dict(edge)
    props.pop("source", None)
    props.pop("target", None)
    props["relation"] = edge["relation"]
    return props


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Import demo KG JSON into Neo4j.")
    parser.add_argument("--kg", type=Path, default=settings.kg_json_path)
    parser.add_argument("--clear", action="store_true", default=settings.clear_neo4j_before_import)
    args = parser.parse_args()

    import_kg(args.kg, clear=args.clear)
    print(f"Imported KG from {args.kg} into {settings.neo4j_uri}/{settings.neo4j_database}")


if __name__ == "__main__":
    main()
