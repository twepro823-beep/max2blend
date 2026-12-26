"""max2blend: Pure-Python Autodesk 3ds Max (.max) binary parser and Blender converter."""

from .ole2 import OLE2File
from .max_parser import MaxFile, MaxScene, MaxNode, MaxMesh, MaxMaterial, parse_max_file
from .maya_parser import MayaScene, MayaNode, MayaMesh, MayaMaterial, parse_maya_ascii

__all__ = [
    "OLE2File",
    "MaxFile",
    "MaxScene",
    "MaxNode",
    "MaxMesh",
    "MaxMaterial",
    "parse_max_file",
    "MayaScene",
    "MayaNode",
    "MayaMesh",
    "MayaMaterial",
    "parse_maya_ascii",
]
__version__ = "0.3.0"
