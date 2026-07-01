"""Motor de búsqueda y extracción de contenido web.

Expone dos capacidades reutilizables:
    query_combined(query)   -> lista de resultados {title, href, body}
    scrape_all_async(urls)  -> contenido limpio (markdown) de varias páginas
"""

import asyncio
import concurrent.futures

import httpx
import primp
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from ddgs import DDGS

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
)

SEARXNG_INSTANCES = [
    "https://paulgo.io",
    "https://opnxng.com",
    "https://ooglester.com",
    "https://copp.gg",
    "https://search.catboy.house",
    "https://search.mdosch.de",
    "https://searx.dresden.network",
    "https://priv.au",
    "https://searx.be",
    "https://searx.work",
]


# --------------------------------- Búsqueda ---------------------------------

def query_ddg(query):
    try:
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=8))
    except Exception:
        return []


def query_searxng_instance(inst, query):
    client = primp.Client(impersonate="random")

    # 1. API JSON.
    try:
        r = client.get(f"{inst.rstrip('/')}/search?q={query}&format=json", timeout=3.0)
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return [
                    {
                        "title": i.get("title", ""),
                        "href": i.get("url", ""),
                        "body": i.get("content", ""),
                    }
                    for i in results
                ]
    except Exception:
        pass

    # 2. Fallback: scraping del HTML de resultados.
    try:
        r = client.get(f"{inst.rstrip('/')}/search?q={query}", timeout=3.0)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            formatted = []
            for res in soup.select(".result, article, .result-default"):
                title_el = res.select_one("h3 a, h4 a, .result_header a") or \
                    res.select_one("a:not(.url_header)")
                desc_el = res.select_one(".content, .result-content, p, .snippet")
                if not title_el:
                    continue
                href = title_el.get("href")
                if href and not href.startswith(("/", "#")):
                    formatted.append({
                        "title": title_el.get_text(strip=True),
                        "href": href,
                        "body": desc_el.get_text(strip=True) if desc_el else "",
                    })
            if formatted:
                return formatted
    except Exception:
        pass

    return None


def query_searxng(query):
    """Consulta varias instancias en paralelo y devuelve la primera con éxito."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SEARXNG_INSTANCES)) as ex:
        futures = [ex.submit(query_searxng_instance, inst, query) for inst in SEARXNG_INSTANCES]
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            if res:
                return res
    return []


def query_combined(query, min_results=4, overall_timeout=5.0):
    """Consulta DDG y SearXNG en paralelo y devuelve en cuanto uno entrega
    suficientes resultados, sin esperar al motor más lento."""
    results = []
    seen = set()

    def add(items):
        for item in items or []:
            norm = item.get("href", "").rstrip("/").lower().replace("https://", "http://")
            if norm and norm not in seen:
                seen.add(norm)
                results.append(item)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    futures = [executor.submit(query_ddg, query), executor.submit(query_searxng, query)]
    try:
        for fut in concurrent.futures.as_completed(futures, timeout=overall_timeout):
            try:
                add(fut.result())
            except Exception:
                pass
            if len(results) >= min_results:
                break
    except concurrent.futures.TimeoutError:
        pass
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    return results


# --------------------------------- Scraping ---------------------------------

async def scrape_single_async(client, url):
    """Descarga una URL y devuelve {url, title, content} con el texto en markdown."""
    try:
        response = await client.get(url, headers={"User-Agent": USER_AGENT}, timeout=3.0)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        title = (soup.title.string if soup.title else "Sin Título").strip()

        for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                         "iframe", "form", "noscript", "svg", "button", "input"]):
            tag.decompose()

        main = None
        for selector in ["article", '[role="main"]', "main", "#content", "#main",
                         ".post", ".article", ".entry-content"]:
            found = soup.select_one(selector)
            if found and len(found.get_text(strip=True)) > 200:
                main = found
                break
        if not main:
            main = soup.body or soup

        markdown = md(str(main), heading_style="ATX", bullets="-",
                      strip=["img", "button", "form", "input"])

        # Colapsa líneas en blanco consecutivas.
        cleaned = []
        prev_empty = False
        for line in (l.strip() for l in markdown.split("\n")):
            if line:
                cleaned.append(line)
                prev_empty = False
            elif not prev_empty:
                cleaned.append("")
                prev_empty = True

        return {"url": url, "title": title, "content": "\n".join(cleaned).strip()}
    except Exception as e:
        return {"url": url, "title": "Error de extracción",
                "content": f"No se pudo extraer contenido: {e}"}


async def scrape_all_async(urls):
    """Raspa varias URLs en paralelo. Un timeout corto evita que una página lenta
    arrastre a todo el gather (que espera a la más lenta)."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=3.0) as client:
        tareas = [scrape_single_async(client, url) for url in urls]
        return await asyncio.gather(*tareas, return_exceptions=True)
