from enum import Enum

class DocCategory(str, Enum):
    """
    Klassifikation der Dokumententypen im Index.
    Dient als primärer Filter-Metadatensatz für das hybride Retrieval.
    """
    MODULE_HANDBOOK = "MODULE_HANDBOOK"
    REGULATION = "REGULATION"
    FAQ = "FAQ"
    GENERAL = "GENERAL"