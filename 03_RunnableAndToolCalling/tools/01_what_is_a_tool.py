from langchain_core.tools import tool


# calculation perform karta hai
@tool
def add_number(a: int, b: int) -> int:
    """Adds two whole numbers together, Use this when the user ask to add or calculate a sum of two number"""
    return a + b

print(add_number.name)
print(add_number.description)
print(add_number.args)