# mcp_math.py
from fastmcp import FastMCP

mcp = FastMCP("Demo")

@mcp.tool()
def calcular_suma(a: int, b: int) -> int:
    """Suma dos números enteros."""
    return a + b

@mcp.tool()
def calcular_multiplicacion(a: int, b: int) -> int:
    """Multiplica dos números enteros."""
    return a * b

if __name__ == "__main__":
    mcp.run(transport="stdio")
