"""Estilo único para todas las figuras del informe.

El informe se entrega en inglés, así que **los rótulos de las figuras van en inglés**:
una figura en español dentro de un documento en inglés se nota de inmediato. Los
comentarios y los nombres de las funciones siguen en español, como el resto del proyecto.

Todas las figuras comparten tipografía, tamaños y colores para que el documento se lea
como una sola pieza y no como una colección de gráficos sueltos.
"""
from __future__ import annotations

import matplotlib

#: Nombres de clase tal como aparecen en el informe (inglés).
CLASS_EN: dict[int, str] = {0: "no_palm", 1: "palm"}

#: Paleta del informe: azul apagado para la clase negativa, ámbar para la positiva.
AZUL = "#4a7a96"
AMBAR = "#d98841"
GRIS = "#6b6b6b"
VERDE = "#2e7d5b"
ROJO = "#a6342b"

#: Color por experimento, usado en las curvas de entrenamiento.
COLOR_EXPERIMENTO = {"baseline": AZUL, "tuned": AMBAR}


def apply_report_style() -> None:
    """Fija los rcParams de matplotlib para todas las figuras del informe.

    Serif para que combine con el cuerpo del informe en LaTeX, tamaños legibles cuando
    la figura se reduce al ancho de página, y sin marcos superiores ni derechos.
    """
    matplotlib.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.titleweight": "normal",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.6,
            "image.interpolation": "nearest",
        }
    )


def quitar_ejes(ax) -> None:
    """Deja solo la imagen: sin marcos, sin marcas, sin rejilla."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
