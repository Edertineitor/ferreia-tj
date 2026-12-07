"""
FerreIA TJ - Prototipo funcional
================================
Plataforma de comparación de precios y asesoría ferretera en Tijuana.

Mapeo del prototipo a la arquitectura de Azure del proyecto:
  - Azure App Service (FastAPI) ........ este archivo (API REST)
  - Azure SQL Database ................. SQLite local (mismo modelo relacional)
  - Azure Blob Storage ................. carpeta local ./blob_storage
  - Azure Functions (Timer Trigger) .... función actualizar_precios()
  - Azure AI Document Intelligence ..... función parsear_ticket_texto() (OCR simulado)
  - Google Gemini API (RAG+multimodal) . función consultar_gemini() (con modo simulado)
  - Azure Key Vault .................... variables de entorno (GEMINI_API_KEY)

Uso:
  pip install fastapi uvicorn requests python-multipart
  uvicorn ferreia_tj:app --reload           # API en http://127.0.0.1:8000/docs
  python ferreia_tj.py "se me gotea la llave del lavabo"   # demo por consola

Nota: los precios y coordenadas de las sucursales son DATOS DE EJEMPLO (ficticios).
Si no defines GEMINI_API_KEY, el asesor funciona en modo simulado (por palabras clave).
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import os
import random
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi.responses import FileResponse

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

# --------------------------------------------------------------------------
# Configuración (en Azure vendría de Key Vault / App Settings)
# --------------------------------------------------------------------------
DB_PATH = os.getenv("FERREIA_DB", "ferreia.db")
BLOB_DIR = Path(os.getenv("FERREIA_BLOB_DIR", "blob_storage"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
COSTO_POR_KM = float(os.getenv("COSTO_POR_KM", "3.5"))  # MXN por km (combustible)
UBICACION_DEFAULT = (32.5300, -117.0200)  # Zona Río, Tijuana (aprox.)

BLOB_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# Base de datos relacional (equivalente a Azure SQL Database)
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS Sucursales (
    id INTEGER PRIMARY KEY,
    cadena TEXT NOT NULL,
    nombre TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS Productos (
    id INTEGER PRIMARY KEY,
    nombre TEXT NOT NULL,
    categoria TEXT NOT NULL,
    unidad TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS Historial_Precios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    producto_id INTEGER NOT NULL REFERENCES Productos(id),
    sucursal_id INTEGER NOT NULL REFERENCES Sucursales(id),
    precio REAL NOT NULL,
    fecha TEXT NOT NULL
);
"""

SUCURSALES_SEED = [
    (1, "The Home Depot", "Home Depot Zona Río", 32.5255, -117.0150),
    (2, "PETSA", "PETSA Otay", 32.5360, -116.9650),
    (3, "Fix Ferreterías", "Fix Playas", 32.5290, -117.1100),
    (4, "Ferretería El Águila", "El Águila Centro", 32.5300, -117.0330),
]

PRODUCTOS_SEED = [
    (1, 'Cinta teflón 3/4"', "plomería", "pieza"),
    (2, 'Llave de paso 1/2"', "plomería", "pieza"),
    (3, 'Tubo PVC hidráulico 1/2" 6m', "plomería", "pieza"),
    (4, 'Codo PVC 1/2" 90°', "plomería", "pieza"),
    (5, "Pegamento PVC 118 ml", "plomería", "pieza"),
    (6, "Manguera flexible lavabo 40 cm", "plomería", "pieza"),
    (7, "Silicón transparente", "plomería", "pieza"),
    (8, "Cable THW calibre 12", "electricidad", "metro"),
    (9, "Apagador sencillo", "electricidad", "pieza"),
    (10, "Contacto doble", "electricidad", "pieza"),
    (11, "Cinta aislante", "electricidad", "pieza"),
    (12, "Cemento gris 50 kg", "construcción", "saco"),
    (13, "Pintura vinílica blanca 19 L", "pintura", "cubeta"),
    (14, 'Brocha 4"', "pintura", "pieza"),
]

# precio base por producto y factor por sucursal (None = no disponible); datos ficticios
PRECIO_BASE = {1: 20, 2: 95, 3: 110, 4: 8, 5: 55, 6: 75, 7: 85, 8: 14,
               9: 30, 10: 28, 11: 25, 12: 230, 13: 1450, 14: 65}
FACTOR_SUCURSAL = {1: 1.00, 2: 0.92, 3: 1.05, 4: 0.97}
NO_DISPONIBLE = {(4, 13), (4, 8), (3, 12)}  # (sucursal, producto) sin stock


def get_db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    con = get_db()
    con.executescript(SCHEMA)
    if con.execute("SELECT COUNT(*) FROM Productos").fetchone()[0] == 0:
        con.executemany("INSERT INTO Sucursales VALUES (?,?,?,?,?)", SUCURSALES_SEED)
        con.executemany("INSERT INTO Productos VALUES (?,?,?,?)", PRODUCTOS_SEED)
        rnd = random.Random(42)
        hoy = datetime.now().isoformat(timespec="seconds")
        for s_id, f in FACTOR_SUCURSAL.items():
            for p_id, base in PRECIO_BASE.items():
                if (s_id, p_id) in NO_DISPONIBLE:
                    continue
                precio = round(base * f * rnd.uniform(0.97, 1.06), 2)
                con.execute(
                    "INSERT INTO Historial_Precios (producto_id,sucursal_id,precio,fecha) VALUES (?,?,?,?)",
                    (p_id, s_id, precio, hoy),
                )
    con.commit()
    con.close()


def precios_vigentes() -> dict[int, dict[int, float]]:
    """{producto_id: {sucursal_id: precio_mas_reciente}}"""
    con = get_db()
    rows = con.execute(
        """SELECT h.producto_id, h.sucursal_id, h.precio
           FROM Historial_Precios h
           JOIN (SELECT producto_id, sucursal_id, MAX(id) AS mid
                 FROM Historial_Precios GROUP BY producto_id, sucursal_id) u
             ON h.id = u.mid"""
    ).fetchall()
    con.close()
    out: dict[int, dict[int, float]] = {}
    for r in rows:
        out.setdefault(r["producto_id"], {})[r["sucursal_id"]] = r["precio"]
    return out


# --------------------------------------------------------------------------
# IA: Gemini con esquema RAG (el catálogo se inyecta en el prompt)
# --------------------------------------------------------------------------
KITS_SIMULADOS = {  # modo simulado cuando no hay API key
    ("gotea", "fuga", "llave", "lavabo", "regadera"): [(1, 1), (2, 1), (6, 1), (7, 1)],
    ("tubo", "plomer", "pvc", "tubería", "tuberia"): [(3, 2), (4, 4), (5, 1), (1, 1)],
    ("apagador", "luz", "foco", "corto", "eléctric", "electric", "contacto"): [(8, 10), (9, 2), (10, 2), (11, 1)],
    ("pintar", "pintura", "pared"): [(13, 1), (14, 2)],
    ("cemento", "barda", "muro", "piso", "construir"): [(12, 4)],
}


def _catalogo_texto() -> str:
    con = get_db()
    rows = con.execute("SELECT id, nombre, categoria, unidad FROM Productos").fetchall()
    con.close()
    return "\n".join(f"{r['id']}: {r['nombre']} ({r['categoria']}, {r['unidad']})" for r in rows)


def _kit_simulado(texto: str) -> dict:
    t = texto.lower()
    items: dict[int, int] = {}
    for claves, kit in KITS_SIMULADOS.items():
        if any(c in t for c in claves):
            for pid, qty in kit:
                items[pid] = max(items.get(pid, 0), qty)
    return {
        "diagnostico": "(Modo simulado) Kit sugerido por coincidencia de palabras clave.",
        "materiales": [{"producto_id": p, "cantidad": q} for p, q in items.items()],
    }


def consultar_gemini(descripcion: str, imagen: Optional[bytes] = None,
                     mime: str = "image/jpeg") -> dict:
    """Devuelve {'diagnostico': str, 'materiales': [{'producto_id', 'cantidad'}]}"""
    if not GEMINI_API_KEY:
        return _kit_simulado(descripcion)

    prompt = (
        "Eres un asesor técnico de ferretería en Tijuana, México. "
        "Con base en el problema del usuario (y la foto si existe), elige SOLO productos "
        "del siguiente catálogo y estima cantidades razonables.\n\n"
        f"CATÁLOGO:\n{_catalogo_texto()}\n\n"
        f"PROBLEMA DEL USUARIO: {descripcion or '(ver imagen)'}\n\n"
        'Responde únicamente JSON: {"diagnostico": "texto breve", '
        '"materiales": [{"producto_id": int, "cantidad": int}]}'
    )
    parts: list[dict] = [{"text": prompt}]
    if imagen:
        parts.append({"inline_data": {"mime_type": mime,
                                      "data": base64.b64encode(imagen).decode()}})
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    try:
        r = requests.post(
            url,
            headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
            json={"contents": [{"parts": parts}],
                  "generationConfig": {"responseMimeType": "application/json"}},
            timeout=30,
        )
        r.raise_for_status()
        texto = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(texto)
    except Exception as e:  # red, cuota, JSON inválido...
        fallback = _kit_simulado(descripcion)
        fallback["diagnostico"] += f" (Gemini no disponible: {e})"
        return fallback

    validos = {r["id"] for r in get_db().execute("SELECT id FROM Productos")}
    data["materiales"] = [
        {"producto_id": int(m["producto_id"]), "cantidad": max(1, int(m["cantidad"]))}
        for m in data.get("materiales", [])
        if int(m.get("producto_id", -1)) in validos
    ]
    return data


# --------------------------------------------------------------------------
# Algoritmo de "canasta completa": precio + costo de traslado
# --------------------------------------------------------------------------
def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _mejor_ruta(origen: tuple[float, float], paradas: list[tuple[float, float]]) -> float:
    """Distancia mínima (km) de ida y vuelta pasando por todas las paradas (fuerza bruta)."""
    mejor = float("inf")
    for perm in itertools.permutations(paradas):
        pts = [origen, *perm, origen]
        mejor = min(mejor, sum(haversine_km(pts[i], pts[i + 1]) for i in range(len(pts) - 1)))
    return mejor


def comparar_canasta(materiales: list[dict], ubicacion: tuple[float, float]) -> dict:
    """Evalúa todas las combinaciones de sucursales y regresa la más barata
    (costo de productos + costo de traslado)."""
    precios = precios_vigentes()
    con = get_db()
    suc = {r["id"]: dict(r) for r in con.execute("SELECT * FROM Sucursales")}
    prod = {r["id"]: dict(r) for r in con.execute("SELECT * FROM Productos")}
    con.close()

    opciones = []
    ids = list(suc)
    for n in range(1, len(ids) + 1):
        for subset in itertools.combinations(ids, n):
            asignacion, total_prod, factible = [], 0.0, True
            for m in materiales:
                cand = [(precios.get(m["producto_id"], {}).get(s), s) for s in subset]
                cand = [(p, s) for p, s in cand if p is not None]
                if not cand:
                    factible = False
                    break
                p, s = min(cand)
                sub = round(p * m["cantidad"], 2)
                total_prod += sub
                asignacion.append({
                    "producto": prod[m["producto_id"]]["nombre"],
                    "cantidad": m["cantidad"], "precio_unitario": p,
                    "subtotal": sub, "sucursal": suc[s]["nombre"], "_s": s,
                })
            if not factible:
                continue
            usadas = sorted({a["_s"] for a in asignacion})
            km = _mejor_ruta(ubicacion, [(suc[s]["lat"], suc[s]["lon"]) for s in usadas])
            traslado = km * COSTO_POR_KM
            opciones.append({
                "sucursales": [suc[s]["nombre"] for s in usadas],
                "costo_productos": round(total_prod, 2),
                "distancia_km": round(km, 1),
                "costo_traslado": round(traslado, 2),
                "costo_total": round(total_prod + traslado, 2),
                "detalle": [{k: v for k, v in a.items() if k != "_s"} for a in asignacion],
            })
    if not opciones:
        return {"error": "Ninguna combinación de sucursales cubre todos los materiales."}
    opciones.sort(key=lambda o: o["costo_total"])
    una_sola = next((o for o in opciones if len(o["sucursales"]) == 1), None)
    return {"mejor_opcion": opciones[0], "mejor_en_una_sola_tienda": una_sola,
            "alternativas": [{k: v for k, v in o.items() if k != "detalle"} for o in opciones[1:4]]}


# --------------------------------------------------------------------------
# "Azure Functions" (Timer Trigger) y OCR simulado
# --------------------------------------------------------------------------
def actualizar_precios() -> int:
    """Simula el scraper programado: inserta nuevos registros con variación de precio."""
    precios = precios_vigentes()
    con = get_db()
    hoy = datetime.now().isoformat(timespec="seconds")
    n = 0
    for p_id, tiendas in precios.items():
        for s_id, precio in tiendas.items():
            nuevo = round(precio * random.uniform(0.97, 1.04), 2)
            con.execute("INSERT INTO Historial_Precios (producto_id,sucursal_id,precio,fecha) VALUES (?,?,?,?)",
                        (p_id, s_id, nuevo, hoy))
            n += 1
    con.commit()
    con.close()
    return n


def parsear_ticket_texto(texto: str, sucursal_id: int) -> list[dict]:
    """Simula la salida de Azure AI Document Intelligence: líneas 'descripción ... $precio'.
    Hace match difuso con el catálogo y registra el precio en el historial."""
    con = get_db()
    productos = con.execute("SELECT id, nombre FROM Productos").fetchall()
    registrados = []
    for linea in texto.splitlines():
        m = re.search(r"(.+?)\s+\$?\s*(\d+(?:[.,]\d{1,2})?)\s*$", linea.strip())
        if not m:
            continue
        desc, precio = m.group(1).lower(), float(m.group(2).replace(",", "."))
        mejor, score = None, 0
        for p in productos:
            palabras = set(re.findall(r"\w+", p["nombre"].lower()))
            comunes = len(palabras & set(re.findall(r"\w+", desc)))
            if comunes > score:
                mejor, score = p, comunes
        if mejor and score >= 2:
            con.execute("INSERT INTO Historial_Precios (producto_id,sucursal_id,precio,fecha) VALUES (?,?,?,?)",
                        (mejor["id"], sucursal_id, precio, datetime.now().isoformat(timespec="seconds")))
            registrados.append({"producto": mejor["nombre"], "precio": precio})
    con.commit()
    con.close()
    return registrados


# --------------------------------------------------------------------------
# API REST (Azure App Service)
# --------------------------------------------------------------------------
app = FastAPI(title="FerreIA TJ (prototipo)", version="0.1")
@app.get("/")
def frontend():
    return FileResponse(Path(__file__).parent / "index.html")
init_db()


class ConsultaTexto(BaseModel):
    descripcion: str
    lat: float = UBICACION_DEFAULT[0]
    lon: float = UBICACION_DEFAULT[1]


class TicketTexto(BaseModel):
    sucursal_id: int
    texto: str


@app.get("/health")
def health():
    return {"status": "ok", "gemini": "real" if GEMINI_API_KEY else "simulado"}


@app.get("/productos")
def listar_productos():
    precios = precios_vigentes()
    con = get_db()
    rows = [dict(r) for r in con.execute("SELECT * FROM Productos")]
    con.close()
    for r in rows:
        r["precios_por_sucursal"] = precios.get(r["id"], {})
    return rows


@app.get("/sucursales")
def listar_sucursales():
    con = get_db()
    rows = [dict(r) for r in con.execute("SELECT * FROM Sucursales")]
    con.close()
    return rows


@app.post("/asesor")
def asesor_texto(q: ConsultaTexto):
    kit = consultar_gemini(q.descripcion)
    if not kit["materiales"]:
        raise HTTPException(404, "No se pudo armar un kit para esa descripción.")
    return {"diagnostico": kit["diagnostico"],
            "comparacion": comparar_canasta(kit["materiales"], (q.lat, q.lon))}


@app.post("/asesor/foto")
async def asesor_foto(descripcion: str = Form(""), lat: float = Form(UBICACION_DEFAULT[0]),
                      lon: float = Form(UBICACION_DEFAULT[1]), foto: UploadFile = File(...)):
    contenido = await foto.read()
    # En Azure: se guardaría en Blob Storage. Aquí: carpeta local.
    nombre = f"{datetime.now():%Y%m%d%H%M%S}_{Path(foto.filename or 'foto').name}"
    (BLOB_DIR / nombre).write_bytes(contenido)
    kit = consultar_gemini(descripcion, contenido, foto.content_type or "image/jpeg")
    if not kit["materiales"]:
        raise HTTPException(404, "No se pudo armar un kit con esa información.")
    return {"foto_guardada": nombre, "diagnostico": kit["diagnostico"],
            "comparacion": comparar_canasta(kit["materiales"], (lat, lon))}


@app.post("/ocr/ticket")
def ocr_ticket(t: TicketTexto):
    return {"precios_registrados": parsear_ticket_texto(t.texto, t.sucursal_id)}


@app.post("/admin/actualizar-precios")
def endpoint_actualizar():
    return {"registros_nuevos": actualizar_precios()}


# --------------------------------------------------------------------------
# Demo por consola
# --------------------------------------------------------------------------
def _demo(descripcion: str) -> None:
    kit = consultar_gemini(descripcion)
    print(f"\nProblema: {descripcion}\nDiagnóstico: {kit['diagnostico']}")
    if not kit["materiales"]:
        print("No se pudo armar un kit.")
        return
    res = comparar_canasta(kit["materiales"], UBICACION_DEFAULT)
    if "error" in res:
        print(res["error"])
        return
    b = res["mejor_opcion"]
    print(f"\n★ Mejor opción: {' + '.join(b['sucursales'])}")
    for d in b["detalle"]:
        print(f"  - {d['cantidad']} x {d['producto']:<34} ${d['subtotal']:>8.2f}  ({d['sucursal']})")
    print(f"  Productos: ${b['costo_productos']:.2f} | Traslado ({b['distancia_km']} km): "
          f"${b['costo_traslado']:.2f} | TOTAL: ${b['costo_total']:.2f}")
    s = res["mejor_en_una_sola_tienda"]
    if s and s is not b:
        print(f"\nSi prefieres una sola tienda: {s['sucursales'][0]} → ${s['costo_total']:.2f} total")


if __name__ == "__main__":
    _demo(" ".join(sys.argv[1:]) or input("Describe tu problema de ferretería: "))