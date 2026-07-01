"""Agente de investigación web sobre Gemini.

A diferencia de un pipeline fijo, aquí el LLM controla el bucle: decide cuándo
buscar, si reformular la consulta, qué páginas leer y cuándo responder. Usa dos
herramientas (function calling) que ejecuta este módulo.

Función principal:
    generar_respuesta(pregunta, modo)  -> {query, respuesta, fuentes, modo, iteraciones}

Requiere la API key de Gemini en la variable de entorno GEMINI_API_KEY (o .env).
"""

import os
import re
import sys
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from engine import query_combined, scrape_all_async

load_dotenv(Path(__file__).with_name(".env"))

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL = os.environ.get("MODEL", "gemini-2.5-flash")

NUM_RESULTADOS = 5          # resultados de búsqueda que ve el agente
MAX_CHARS_PAGINA = 6000     # tope de contenido devuelto por leer_pagina
MAX_ITERS = {"rapido": 3, "completo": 6}   # rondas de herramientas por modo

SYSTEM_PROMPT = """\
Eres un agente de investigación web. Respondes con información veraz y actualizada
obtenida EXCLUSIVAMENTE mediante tus herramientas.

Estrategia:
- Empieza buscando en la web.
- Si los snippets no bastan{leer}, si los resultados son malos reformula la \
consulta y vuelve a buscar. Puedes usar varias herramientas antes de responder.

Reglas al dar la respuesta final (obligatorias):
- Fundaméntala solo en lo que obtuviste de las herramientas. No inventes datos, \
cifras, fechas ni nombres.
- Si no encuentras la información, responde exactamente: "No encuentro esa \
información en las fuentes consultadas."
- Cita las fuentes con [Fuente N], usando el número que devuelven las herramientas.
- Responde en español, en un único párrafo denso y directo.
"""


class FaltaApiKey(RuntimeError):
    """Se lanza cuando no hay API key de Gemini configurada."""


def get_client():
    if not API_KEY:
        raise FaltaApiKey(
            "No hay API key configurada. Define GEMINI_API_KEY (o un archivo .env)."
        )
    return genai.Client(api_key=API_KEY)


# --------------------------- Registro de fuentes ----------------------------

class Registro:
    """Asigna un número estable a cada URL que el agente descubre o lee."""

    def __init__(self):
        self._por_url = {}
        self._n = 0

    def add(self, title, url, leida=False):
        entrada = self._por_url.get(url)
        if entrada is None:
            self._n += 1
            entrada = {"fuente": self._n, "title": title or url, "url": url, "leida": False}
            self._por_url[url] = entrada
        if leida:
            entrada["leida"] = True
        return entrada["fuente"]

    def usadas(self, respuesta):
        """Fuentes citadas en la respuesta o efectivamente leídas.

        Reconoce citas como [Fuente 2], [2] o [2, 4, 5]: extrae los números de
        cualquier grupo entre corchetes.
        """
        citadas = set()
        for grupo in re.findall(r"\[([^\]]+)\]", respuesta):
            citadas.update(int(n) for n in re.findall(r"\d+", grupo))
        sel = [e for e in self._por_url.values() if e["fuente"] in citadas or e["leida"]]
        if not sel:
            sel = list(self._por_url.values())
        return [
            {"fuente": e["fuente"], "title": e["title"], "url": e["url"]}
            for e in sorted(sel, key=lambda e: e["fuente"])
        ]


# ------------------------------- Herramientas -------------------------------

def _buscar_web(reg, query):
    resultados = query_combined(query)
    salida = []
    for r in resultados[:NUM_RESULTADOS]:
        url = r.get("href")
        if not url:
            continue
        n = reg.add(r.get("title", ""), url)
        salida.append({
            "fuente": n,
            "title": r.get("title", ""),
            "url": url,
            "snippet": (r.get("body", "") or "")[:500],
        })
    return salida or {"aviso": "sin resultados; prueba a reformular la consulta"}


def _leer_pagina(reg, url):
    res = asyncio.run(scrape_all_async([url]))[0]
    if isinstance(res, Exception) or not (res.get("content") or "").strip():
        return {"error": "no se pudo extraer contenido de esta página"}
    n = reg.add(res.get("title", ""), url, leida=True)
    return {"fuente": n, "title": res.get("title", ""), "content": res["content"][:MAX_CHARS_PAGINA]}


_DECL_BUSCAR = types.FunctionDeclaration(
    name="buscar_web",
    description="Busca en internet. Devuelve resultados con fuente, título, url y snippet.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={"query": types.Schema(type=types.Type.STRING, description="Términos de búsqueda.")},
        required=["query"],
    ),
)

_DECL_LEER = types.FunctionDeclaration(
    name="leer_pagina",
    description="Descarga el contenido completo y limpio de una URL concreta.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={"url": types.Schema(type=types.Type.STRING, description="URL a leer.")},
        required=["url"],
    ),
)


def _config(modo):
    decls = [_DECL_BUSCAR]
    leer_txt = ""
    if modo == "completo":
        decls.append(_DECL_LEER)
        leer_txt = ", lee con leer_pagina las páginas más prometedoras"
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(leer=leer_txt),
        tools=[types.Tool(function_declarations=decls)],
        temperature=0.2,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


# --------------------------------- Agente -----------------------------------

def generar_respuesta(pregunta, modo="completo"):
    """Ejecuta el bucle del agente: el LLM decide qué herramientas usar y cuándo
    responder. Devuelve un dict estructurado. Lanza FaltaApiKey / ValueError."""
    client = get_client()
    reg = Registro()
    config = _config(modo)
    contents = [types.Content(role="user", parts=[types.Part(text=pregunta)])]
    max_iters = MAX_ITERS.get(modo, 6)

    respuesta = ""
    iteraciones = 0
    for iteraciones in range(1, max_iters + 1):
        resp = client.models.generate_content(model=MODEL, contents=contents, config=config)
        if not resp.candidates:
            break
        parts = resp.candidates[0].content.parts or []
        llamadas = [p.function_call for p in parts if getattr(p, "function_call", None)]

        if not llamadas:
            respuesta = resp.text or ""
            break

        # El LLM pidió herramientas: las ejecutamos y le devolvemos los resultados.
        contents.append(resp.candidates[0].content)
        respuestas = []
        for fc in llamadas:
            args = dict(fc.args) if fc.args else {}
            if fc.name == "buscar_web":
                result = _buscar_web(reg, args.get("query", ""))
            elif fc.name == "leer_pagina":
                result = _leer_pagina(reg, args.get("url", ""))
            else:
                result = {"error": f"herramienta desconocida: {fc.name}"}
            respuestas.append(types.Part.from_function_response(
                name=fc.name, response={"resultado": result}))
        contents.append(types.Content(role="user", parts=respuestas))
    else:
        # Se agotaron las rondas: forzamos una respuesta final sin herramientas.
        cierre = types.Content(role="user", parts=[types.Part(
            text="Responde ahora con la información que ya tienes, citando fuentes.")])
        resp = client.models.generate_content(
            model=MODEL,
            contents=contents + [cierre],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT.format(leer=""), temperature=0.2),
        )
        respuesta = resp.text or ""

    if not respuesta.strip():
        raise ValueError("El agente no produjo una respuesta.")

    return {
        "query": pregunta,
        "respuesta": respuesta,
        "fuentes": reg.usadas(respuesta),
        "modo": modo,
        "iteraciones": iteraciones,
    }


if __name__ == "__main__":
    pregunta = " ".join(sys.argv[1:]) or input("Pregunta: ").strip()
    if not pregunta:
        sys.exit("No escribiste ninguna pregunta.")
    try:
        r = generar_respuesta(pregunta)
    except (FaltaApiKey, ValueError) as e:
        sys.exit(f"[ERROR] {e}")
    print(r["respuesta"])
    print(f"\n({r['iteraciones']} iteraciones)")
    print("Fuentes:")
    for f in r["fuentes"]:
        print(f"  [{f['fuente']}] {f['url']}")
