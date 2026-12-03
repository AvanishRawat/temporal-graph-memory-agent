"""Legacy Graphiti pilot: Neo4j connection smoke test (not used in the final results).
Reads NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE from .env, connects Graphiti, and builds its
indices and constraints on that database (writes schema only, no data). Needs graphiti-core.
    python ingestion/smoke_test.py
"""
import asyncio
import os
from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver

load_dotenv()

async def main():
       """Connect Graphiti to Neo4j from .env and build its indices and constraints."""
       driver = Neo4jDriver(
           uri=os.environ["NEO4J_URI"],
           user=os.environ["NEO4J_USER"],
           password=os.environ["NEO4J_PASSWORD"],
           database=os.environ.get("NEO4J_DATABASE", "neo4j"),
       )
       graphiti = Graphiti(graph_driver=driver)
       try:
           await graphiti.build_indices_and_constraints()
           print("Connected to Neo4j and built indices.")
       finally:
           await graphiti.close()

asyncio.run(main())