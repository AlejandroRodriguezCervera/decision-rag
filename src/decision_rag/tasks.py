"""The three decisions the pipeline delegates, written as typed questions.

The wording was fixed before looking at any result and is the same for every decision
model and both corpora.
"""

from __future__ import annotations

from decision_rag.data import Example, Passage

NONE_KEY = "none"

LAWS = {
    "CE": "Constitución Española: derechos fundamentales, instituciones del Estado",
    "ET": "Estatuto de los Trabajadores: contratos, jornada, vacaciones, despido",
    "LGSS": "Ley General de la Seguridad Social: cotización, pensiones, desempleo, bajas",
    "LAU": "Ley de Arrendamientos Urbanos: alquiler de viviendas y locales",
    "LPH": "Ley de Propiedad Horizontal: comunidades de vecinos",
    "TRLGDCU": "Ley de Consumidores y Usuarios: compras, garantías, desistimiento",
    "LPAC": "Ley de Procedimiento Administrativo Común: trámites, plazos, recursos",
    "LOPDGDD": "Ley de Protección de Datos y derechos digitales",
    "LIRPF": "Ley del IRPF: impuesto sobre la renta de las personas físicas",
    "LGT": "Ley General Tributaria: deudas, inspección y sanciones tributarias",
    "LSV": "Ley de Tráfico y Seguridad Vial: conducción, multas, permisos y puntos",
    "LRJSP": "Ley de Régimen Jurídico del Sector Público: organización y responsabilidad "
    "de las administraciones",
}


def pointwise_request(question: str, passage: Passage) -> dict:
    """One yes/no question about one passage."""
    return {
        "state": {"question": question, "passage": passage.full_text},
        "questions": {
            "relevant": {
                "type": "noul",
                "instructions": "Does the passage contain the answer to the question?",
            }
        },
    }


def listwise_request(example: Example) -> dict:
    """One choice among all the candidates, with an explicit way out.

    The passages go in the state and the options stay short: some models truncate long
    option descriptions without warning, which would hide most of each passage.
    """
    keys = [f"p{i}" for i in range(1, len(example.passages) + 1)]
    options = {k: f"Passage {k}" for k in keys}
    options[NONE_KEY] = "None of the passages contains the answer"
    return {
        "state": {
            "question": example.question,
            "passages": {k: p.full_text for k, p in zip(keys, example.passages, strict=True)},
        },
        "questions": {
            "best": {
                "type": "choice",
                "instructions": "Which passage contains the answer to the question?",
                "criteria": options,
            }
        },
    }


def routing_request(question: str) -> dict:
    """Pick the law to search before retrieving anything."""
    options = dict(LAWS)
    options[NONE_KEY] = "None of these laws regulates the matter"
    return {
        "state": {"question": question},
        "questions": {
            "law": {
                "type": "choice",
                "instructions": "Which Spanish law answers the question?",
                "criteria": options,
            }
        },
    }
