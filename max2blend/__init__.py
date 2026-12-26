"""max2blend: Pure-Python Autodesk 3ds Max (.max) binary parser and Blender converter."""

from .ole2 import OLE2File
from .max_parser import MaxFile, MaxScene, MaxNode, MaxMesh, MaxMaterial, parse_max_file

__all__ = [
    "OLE2File",
    "MaxFile",
    "MaxScene",
    "MaxNode",
    "MaxMesh",
    "MaxMaterial",
    "parse_max_file",
]
__version__ = "0.1.0"
