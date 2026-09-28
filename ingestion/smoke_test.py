import asyncio
import os
from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver

load_dotenv()

async def main():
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