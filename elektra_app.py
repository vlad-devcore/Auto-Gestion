"""
Elektra Vendedor Pro — Flask + EasyOCR
======================================
Instalación (una sola vez):
    pip install flask easyocr pillow numpy

Ejecutar:
    python elektra_app.py

Luego abre:  http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import easyocr
import base64
import re
import io
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

app = Flask(__name__)

print("⏳ Cargando modelo EasyOCR (solo la primera vez)...")
reader = easyocr.Reader(['es', 'en'], gpu=False)
print("✅ EasyOCR listo.")


def preprocesar_imagen(pil_img: Image.Image) -> Image.Image:
    MAX_W = 2000
    MIN_W = 1200
    w, h = pil_img.size
    if w < MIN_W:
        factor = MIN_W / w
        pil_img = pil_img.resize((int(w * factor), int(h * factor)), Image.LANCZOS)
        w, h = pil_img.size
    if w > MAX_W:
        pil_img = pil_img.resize((MAX_W, int(h * MAX_W / w)), Image.LANCZOS)
    pil_img = pil_img.convert("RGB")
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.8)
    pil_img = ImageEnhance.Sharpness(pil_img).enhance(2.0)
    brillo_medio = np.array(pil_img.convert("L")).mean()
    if brillo_medio < 100:
        pil_img = ImageEnhance.Brightness(pil_img).enhance(1.4)
    return pil_img


def normalizar_ocr(texto: str) -> str:
    reemplazos = [
        (r'C[ao]p[auo][co][il1]d[ao]d\s+d[il1]s[pn][o0]n[il1]bl[eo]', 'Capacidad disponible', re.IGNORECASE),
        (r'C[ao]p[auo][co][il1]d[ao]d\s+[JD][il1]s[pn][o0]n[il1]bl[eo]', 'Capacidad disponible', re.IGNORECASE),
        (r'[KCG][pao][ao]c[il1]d[ao]d\s+d[il1]s', 'Capacidad dis', re.IGNORECASE),
        (r'M[o0]v[il1][il1]?d[ao]d', 'Movilidad', re.IGNORECASE),
        (r'H[o0][gq][ao]r', 'Hogar', re.IGNORECASE),
        (r'C[o0]n[eo]ct[il1]v[il1]?d[ao]d', 'Conectividad', re.IGNORECASE),
        (r'C[o0]n[eo]cu?v[il1]?d[ao]d', 'Conectividad', re.IGNORECASE),
        (r'El[eo]ct[il1]v[o0]', 'Efectivo', re.IGNORECASE),
        (r'E[fl][eo]ct[il1]v[o0]', 'Efectivo', re.IGNORECASE),
        (r'C[eo][il1][u\|][il1]l?[ao]r?', 'Celular', re.IGNORECASE),
        (r'[\{\[\(]\s*(\d)', r'$\1', 0),
        (r'\bS\s*(\d{3,4})\b', r'$\1', 0),
    ]
    for patron, reemplazo, flags in reemplazos:
        if flags:
            texto = re.sub(patron, reemplazo, texto, flags=flags)
        else:
            texto = re.sub(patron, reemplazo, texto)
    return texto


def extraer_monto(linea: str) -> int | None:
    m = re.search(r'[\$\{\[\(S5]?\s*(\d{2,5})(?:[.,]\d{1,2})?(?:\s|$)', linea)
    if m:
        n = int(m.group(1))
        if 50 <= n <= 5000:
            return n
    return None


def bbox_centro_y(bbox):
    ys = [p[1] for p in bbox]
    return (min(ys) + max(ys)) / 2

def bbox_centro_x(bbox):
    xs = [p[0] for p in bbox]
    return (min(xs) + max(xs)) / 2

def bbox_y_min(bbox):
    return min(p[1] for p in bbox)

def bbox_x_min(bbox):
    return min(p[0] for p in bbox)


def parsear_texto_ocr(resultados: list, img_w: int, img_h: int) -> dict:
    datos = {
        "nombre": None, "telefono": None,
        "capMovilidad": None, "capHogar": None,
        "capConectividad": None, "capEfectivo": None,
    }
    if not resultados:
        return datos

    items = []
    for bbox, texto, conf in resultados:
        cy = bbox_centro_y(bbox) / img_h
        cx = bbox_centro_x(bbox) / img_w
        ay = bbox_y_min(bbox) / img_h
        ax = bbox_x_min(bbox) / img_w
        texto_norm = normalizar_ocr(texto)
        items.append({
            "texto_raw": texto, "texto": texto_norm, "conf": conf,
            "cy": cy, "cx": cx, "ay": ay, "ax": ax, "bbox": bbox,
        })

    items.sort(key=lambda x: x["cy"])

    print("\n── ITEMS ORDENADOS POR POSICIÓN ──")
    for it in items:
        print(f"  Y={it['cy']:.2f} X={it['cx']:.2f} [{it['conf']:.2f}] {it['texto']}")

    y_inicio_pantalla = 0.0
    patron_titulo = re.compile(
        r'(Datos\s+de\s+mi|Informaci[o0]n\s+de\s+su|D[ao]t[ao]s\s+d[eo])',
        re.IGNORECASE
    )
    for it in items:
        if patron_titulo.search(it["texto"]):
            y_inicio_pantalla = max(0.0, it["cy"] - 0.05)
            print(f"  ✓ Pantalla Elektra detectada en Y={it['cy']:.2f}")
            break

    items_pantalla = [it for it in items if it["cy"] >= y_inicio_pantalla]
    if not items_pantalla:
        items_pantalla = items

    y_max_nombre = y_inicio_pantalla + 0.30
    excluir_nombre = re.compile(
        r'(datos\s+de\s+mi|cliente\s+[úu]nico|informaci[oó]n\s+de\s+su|'
        r'l[ií]nea\s+de\s+cr[eé]dito|capacidad|disponible|contacto|'
        r'historial|gestionar|opci[oó]n\s+de\s+pago|sucursal|'
        r'informaci[oó]n\s+adicional|agregar\s+tel[eé]fono|'
        r'\bcliente\b|\b[úu]nico\b|\bnivel\b|\bcelular\b|\bcasa\b|'
        r'\bhogar\b|\bmovilidad\b|\bconectividad\b|\befectivo\b|'
        r'\bsemanal\b|\bcr[eé]dito\b|\bl[ií]nea\b|\bcontacto\b|'
        r'ver\s+m[aá]s|gestionar\s+a\s+mi)',
        re.IGNORECASE
    )

    candidatos_nombre = []
    for it in items_pantalla:
        if it["cy"] > y_max_nombre:
            continue
        if it["cx"] < 0.25:
            continue
        t = it["texto"].strip()
        solo_letras = re.sub(r'[^A-Za-záéíóúüñÁÉÍÓÚÜÑ\s\']', '', t).strip()
        palabras = [p for p in solo_letras.split() if len(p) >= 2]
        if (len(palabras) >= 2 and len(solo_letras) >= 5
                and not excluir_nombre.search(t)
                and not re.search(r'\d', t)
                and it["conf"] >= 0.25):
            candidatos_nombre.append(it)

    if candidatos_nombre:
        mejor = max(candidatos_nombre, key=lambda x: x["conf"])
        nombre_limpio = re.sub(r'[^A-Za-záéíóúüñÁÉÍÓÚÜÑ\s\']', '', mejor["texto"]).strip()
        nombre_limpio = re.sub(r'\s{2,}', ' ', nombre_limpio)
        datos["nombre"] = nombre_limpio.title()
        print(f"  ✓ Nombre: '{datos['nombre']}'")

    patrones_cap = {
        "capHogar":        re.compile(r'Hogar',        re.IGNORECASE),
        "capMovilidad":    re.compile(r'Movilidad',    re.IGNORECASE),
        "capConectividad": re.compile(r'Conectividad', re.IGNORECASE),
        "capEfectivo":     re.compile(r'Efectivo',     re.IGNORECASE),
    }
    patrones_raw = {
        "capHogar":        re.compile(r'H[o0][gq][ao]r', re.IGNORECASE),
        "capMovilidad":    re.compile(r'M[o0]v[il1]', re.IGNORECASE),
        "capConectividad": re.compile(r'C[o0]n[eo]c', re.IGNORECASE),
        "capEfectivo":     re.compile(r'E[fl][eo]c', re.IGNORECASE),
    }

    for it_etq in items_pantalla:
        t = it_etq["texto"]
        for clave in list(patrones_cap.keys()):
            if datos[clave] is not None:
                continue
            if not (patrones_cap[clave].search(t) or patrones_raw[clave].search(t)):
                continue
            n = extraer_monto(t)
            if n:
                datos[clave] = n
                continue
            TOLERANCIA_Y = 0.04
            for it_num in items_pantalla:
                if abs(it_num["cy"] - it_etq["cy"]) <= TOLERANCIA_Y:
                    n = extraer_monto(it_num["texto"])
                    if n:
                        datos[clave] = n
                        break
            if datos[clave] is None:
                idx = items_pantalla.index(it_etq)
                for it_sig in items_pantalla[idx+1: idx+4]:
                    n = extraer_monto(it_sig["texto"])
                    if n:
                        datos[clave] = n
                        break

    patron_celular = re.compile(r'C[eo][il1][u\|l][il1]?l?[ao]r?', re.IGNORECASE)
    patron_casa    = re.compile(r'\bC[ao]s[ao]\b', re.IGNORECASE)

    for i, it in enumerate(items_pantalla):
        if patron_casa.search(it["texto"]) and not patron_celular.search(it["texto"]):
            continue
        if patron_celular.search(it["texto"]):
            digitos = re.sub(r'[^0-9]', '', it["texto"])
            if len(digitos) >= 10:
                datos["telefono"] = digitos[-10:]
                break
            if i + 1 < len(items_pantalla):
                sig = items_pantalla[i + 1]
                if not patron_casa.search(sig["texto"]):
                    digitos += re.sub(r'[^0-9]', '', sig["texto"])
                    if len(digitos) >= 10:
                        datos["telefono"] = digitos[-10:]
                        break

    if not datos["telefono"]:
        for it in items_pantalla:
            if patron_casa.search(it["texto"]):
                continue
            d = re.sub(r'[^0-9]', '', it["texto"])
            if len(d) == 10 and d[0] in '789':
                datos["telefono"] = d
                break

    print("── DATOS FINALES ──", datos)
    return datos


@app.route('/ocr', methods=['POST'])
def ocr():
    try:
        body     = request.get_json(force=True)
        b64_data = body.get('imagen', '')
        img_bytes = base64.b64decode(b64_data)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_proc = preprocesar_imagen(pil_img)
        img_np   = np.array(img_proc)
        img_h, img_w = img_np.shape[:2]
        resultados = reader.readtext(
            img_np, detail=1, paragraph=False,
            min_size=10, text_threshold=0.4, low_text=0.3, link_threshold=0.3,
        )
        datos = parsear_texto_ocr(resultados, img_w, img_h)
        return jsonify({"ok": True, "datos": datos})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 500


HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Elektra · Vendedor Pro</title>
<link href="https://fonts.googleapis.com/css2?family=Archivo+Black&family=Archivo:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --r: #E8002D;
  --r2: #c4001f;
  --r3: #ff1a4a;
  --gold: #C9860A;
  --gold2: #f0a820;
  --bg: #0A0A0C;
  --bg2: #111115;
  --bg3: #18181e;
  --bg4: #1e1e26;
  --border: rgba(255,255,255,.07);
  --border2: rgba(255,255,255,.12);
  --text: #F2F2F4;
  --muted: #7a7a8e;
  --muted2: #55556a;
  --green: #00C853;
  --green2: #00a844;
  --rad: 18px;
  --rad-sm: 12px;
}
*, *::before, *::after { margin:0; padding:0; box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
html { font-size: 16px; scroll-behavior: smooth; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Archivo', sans-serif;
  min-height: 100dvh;
  overflow-x: hidden;
  -webkit-font-smoothing: antialiased;
}

/* ── NOISE TEXTURE OVERLAY ── */
body::before {
  content:'';
  position:fixed;
  inset:0;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.04'/%3E%3C/svg%3E");
  pointer-events:none;
  z-index:0;
  opacity:.5;
}

/* ── HEADER ── */
header {
  position: sticky; top: 0; z-index: 100;
  background: rgba(10,10,12,.85);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  border-bottom: 1px solid var(--border);
  padding: 0 16px;
  height: 58px;
  display: flex; align-items: center; gap: 12px;
}
.logo {
  background: var(--r);
  color: white;
  font-family: 'Archivo Black', sans-serif;
  font-size: 15px;
  letter-spacing: 3px;
  padding: 6px 12px;
  border-radius: 6px;
  flex-shrink: 0;
}
.header-title {
  font-family: 'Archivo Black', sans-serif;
  font-size: 16px;
  letter-spacing: 1.5px;
  flex: 1;
  color: var(--text);
}
.header-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--green);
  box-shadow: 0 0 10px var(--green);
  animation: blink 2.5s ease infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

/* ── MAIN LAYOUT ── */
main {
  position: relative; z-index: 1;
  max-width: 440px; margin: 0 auto;
  padding: 16px 14px 110px;
  display: flex; flex-direction: column; gap: 10px;
}

/* ── CARDS ── */
.card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: var(--rad);
  overflow: hidden;
}
.card-body { padding: 16px; }
.section-title {
  font-family: 'Archivo Black', sans-serif;
  font-size: 10px;
  letter-spacing: 3px;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 14px;
}

/* ── SCANNER HERO ── */
.scanner-hero {
  background: linear-gradient(135deg, #0d0d12 0%, #1a0810 50%, #0d0d12 100%);
  border: 1px solid rgba(232,0,45,.2);
  border-radius: var(--rad);
  padding: 20px 16px;
  position: relative;
  overflow: hidden;
}
.scanner-hero::before {
  content:'';
  position:absolute;
  top:-60px; left:-60px;
  width:200px; height:200px;
  background: radial-gradient(circle, rgba(232,0,45,.15) 0%, transparent 70%);
  pointer-events:none;
}
.scanner-hero::after {
  content:'';
  position:absolute;
  bottom:-40px; right:-40px;
  width:160px; height:160px;
  background: radial-gradient(circle, rgba(201,134,10,.1) 0%, transparent 70%);
  pointer-events:none;
}
.scanner-label {
  font-family: 'Archivo Black', sans-serif;
  font-size: 18px;
  letter-spacing: .5px;
  margin-bottom: 4px;
  position: relative; z-index:1;
}
.scanner-sub {
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 18px;
  line-height: 1.5;
  position: relative; z-index:1;
}
.scanner-sub strong { color: rgba(255,255,255,.5); font-weight:500; }
.btn-scan {
  width: 100%;
  background: var(--r);
  color: white;
  border: none;
  border-radius: var(--rad-sm);
  padding: 15px;
  font-family: 'Archivo Black', sans-serif;
  font-size: 14px;
  letter-spacing: 2px;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center; gap: 10px;
  transition: all .2s;
  position: relative; z-index:1;
  box-shadow: 0 4px 24px rgba(232,0,45,.35);
}
.btn-scan:active { transform: scale(.97); opacity:.9; }
.scan-icon {
  width: 22px; height: 22px;
  border: 2.5px solid rgba(255,255,255,.8);
  border-radius: 5px;
  display:flex; align-items:center; justify-content:center;
  font-size:11px;
  flex-shrink:0;
}

/* OCR status */
.ocr-pill {
  display: none; align-items: center; gap: 8px;
  padding: 10px 14px;
  border-radius: 10px;
  font-size: 12px; font-weight: 600;
  margin-top: 12px;
  position: relative; z-index:1;
}
.ocr-pill.show { display: flex; }
.ocr-pill.loading { background: rgba(124,58,237,.15); border:1px solid rgba(124,58,237,.3); color:#a78bfa; }
.ocr-pill.success { background: rgba(0,200,83,.1); border:1px solid rgba(0,200,83,.25); color: var(--green); }
.ocr-pill.error   { background: rgba(232,0,45,.1); border:1px solid rgba(232,0,45,.25); color: #ff6b6b; }
.spin { width:14px;height:14px;border:2px solid currentColor;border-top-color:transparent;border-radius:50%;animation:spin .6s linear infinite;flex-shrink:0; }
@keyframes spin { to { transform:rotate(360deg); } }

/* ── FORM FIELDS ── */
.fields { display:flex; flex-direction:column; gap:14px; }
.field { display:flex; flex-direction:column; gap:6px; }
label {
  font-size: 10px; font-weight: 700;
  letter-spacing: 2px; text-transform: uppercase;
  color: var(--muted);
}
input[type=text], input[type=tel], input[type=number] {
  background: var(--bg3);
  border: 1px solid var(--border2);
  color: var(--text);
  font-family: 'Archivo', sans-serif;
  font-size: 16px; font-weight: 500;
  padding: 14px 16px;
  border-radius: var(--rad-sm);
  transition: border-color .2s, box-shadow .2s;
  width: 100%;
  -webkit-appearance: none;
}
input:focus { outline:none; border-color: var(--r); box-shadow: 0 0 0 3px rgba(232,0,45,.12); background: var(--bg4); }
input::placeholder { color: var(--muted2); }
.pfx-wrap { position:relative; }
.pfx-wrap .pfx { position:absolute; left:16px; top:50%; transform:translateY(-50%); color:var(--gold2); font-weight:700; font-size:16px; pointer-events:none; }
.pfx-wrap input { padding-left:32px; }

/* Chips */
.chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:4px; }
.chip {
  background: var(--bg3); border:1px solid var(--border2);
  color: var(--muted); font-size:11px; font-weight:600;
  padding:5px 12px; border-radius:30px; cursor:pointer;
  font-family:'Archivo',sans-serif; transition:all .15s;
}
.chip:active { border-color:var(--r); color:var(--r); background:rgba(232,0,45,.08); }

/* ── CAP GRID ── */
.cap-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.cap-item { display:flex; flex-direction:column; gap:5px; }
.cap-label {
  font-size: 9px; font-weight:700; letter-spacing:2px;
  text-transform:uppercase; color:var(--muted);
  display:flex; align-items:center; gap:5px;
}
.cap-dot { width:6px;height:6px;border-radius:50%;flex-shrink:0; }
.dot-mov { background:#3b82f6; }
.dot-hog { background:#f59e0b; }
.dot-con { background:#8b5cf6; }
.dot-efe { background:var(--green); }

/* ── FIRMANTE ROW ── */
.firmante-row { display:flex; align-items:center; gap:12px; }
.avatar {
  width:42px; height:42px; border-radius:50%;
  background: linear-gradient(135deg, var(--r), #ff6b8a);
  display:flex; align-items:center; justify-content:center;
  font-size:18px; flex-shrink:0;
  box-shadow: 0 4px 16px rgba(232,0,45,.3);
}
.firmante-row .field { flex:1; margin:0; }

/* ── LOCATION CARD ── */
.loc-card {
  background: linear-gradient(135deg, rgba(201,134,10,.08), rgba(201,134,10,.03));
  border: 1px solid rgba(201,134,10,.2);
  border-radius: var(--rad);
  padding: 16px;
  display:flex; align-items:center; gap:14px;
  text-decoration:none;
  transition: all .2s;
}
.loc-card:active { transform:scale(.98); }
.loc-icon {
  width:46px; height:46px;
  background: linear-gradient(135deg, var(--gold), var(--gold2));
  border-radius:12px;
  display:flex; align-items:center; justify-content:center;
  font-size:22px; flex-shrink:0;
  box-shadow: 0 4px 16px rgba(201,134,10,.3);
}
.loc-info .loc-name {
  font-family:'Archivo Black',sans-serif;
  font-size:14px; letter-spacing:.5px; color:var(--text);
  margin-bottom:2px;
}
.loc-info .loc-sub { font-size:11px; color:var(--muted); }
.loc-arrow { margin-left:auto; color:var(--gold2); font-size:22px; }

/* ── GENERATE BTN ── */
.btn-generar {
  width:100%;
  background: linear-gradient(135deg, var(--r) 0%, #ff1a4a 100%);
  color:white; border:none; border-radius:var(--rad-sm);
  padding:18px;
  font-family:'Archivo Black',sans-serif;
  font-size:16px; letter-spacing:3px;
  cursor:pointer; transition:all .2s;
  box-shadow: 0 6px 30px rgba(232,0,45,.4);
}
.btn-generar:active { transform:scale(.97); }

/* ── RESULTS ── */
#resultado { display:none; flex-direction:column; gap:10px; }

/* Products horizontal scroll */
.prods-header { display:flex; align-items:center; justify-content:space-between; margin-bottom:14px; }
.prods-count {
  background: rgba(232,0,45,.12); color:var(--r);
  font-size:10px; font-weight:700; letter-spacing:1px;
  padding:3px 10px; border-radius:30px;
}
.prod-scroll {
  display:flex; gap:8px; overflow-x:auto; padding-bottom:4px;
  -webkit-overflow-scrolling:touch; scrollbar-width:none;
  margin: 0 -16px; padding: 0 16px 4px;
}
.prod-scroll::-webkit-scrollbar { display:none; }
.prod-card {
  flex: 0 0 148px;
  background: var(--bg3);
  border: 1px solid var(--border2);
  border-radius: var(--rad-sm);
  padding: 14px 12px;
  position:relative;
  transition: border-color .2s;
}
.prod-card.top {
  border-color: rgba(201,134,10,.4);
  background: linear-gradient(145deg, rgba(201,134,10,.06), var(--bg3));
}
.prod-card.bonus {
  border-color: rgba(232,0,45,.3);
  background: linear-gradient(145deg, rgba(232,0,45,.06), var(--bg3));
}
.prod-cat {
  font-size:8px; font-weight:700; letter-spacing:2.5px;
  text-transform:uppercase; color:var(--muted); margin-bottom:5px;
}
.prod-name {
  font-family:'Archivo Black',sans-serif;
  font-size:12px; line-height:1.3; margin-bottom:4px; color:var(--text);
}
.prod-type { font-size:10px; color:var(--muted); }
.prod-badge {
  position:absolute; top:8px; right:8px;
  font-size:7px; font-weight:700; letter-spacing:1px;
  padding:3px 6px; border-radius:4px;
}
.badge-gold { background:rgba(201,134,10,.2); color:var(--gold2); }
.badge-free { background:rgba(232,0,45,.15); color:#ff6b6b; }

/* Message card */
.msg-card { overflow:hidden; }
.msg-topbar {
  padding: 13px 16px;
  background: var(--bg3);
  border-bottom: 1px solid var(--border);
  display:flex; align-items:center; justify-content:space-between;
}
.msg-wa-row { display:flex; align-items:center; gap:8px; }
.wa-icon {
  width:28px; height:28px;
  background: #25D366;
  border-radius:50%;
  display:flex; align-items:center; justify-content:center;
  font-size:14px;
  box-shadow: 0 2px 10px rgba(37,211,102,.3);
}
.msg-label { font-size:13px; font-weight:600; }
.char-count { font-size:10px; color:var(--muted); }
.msg-body {
  padding: 20px 16px;
  min-height: 140px;
  background: var(--bg2);
}
.msg-text {
  font-size: 13.5px; line-height: 1.8;
  color: rgba(255,255,255,.85);
  white-space: pre-wrap;
  display:none;
}
.msg-text.show { display:block; }
.msg-actions {
  padding: 12px 16px;
  background: var(--bg3);
  border-top: 1px solid var(--border);
  display:flex; flex-direction:column; gap:8px;
}
.actions-row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.btn-act {
  padding:13px 12px;
  border-radius:var(--rad-sm); border:none;
  cursor:pointer; font-family:'Archivo',sans-serif;
  font-size:13px; font-weight:700;
  display:flex; align-items:center; justify-content:center; gap:6px;
  transition:all .2s; text-decoration:none;
}
.btn-copy { background:var(--bg4); border:1px solid var(--border2); color:var(--text); }
.btn-copy:active { border-color:var(--r); color:var(--r); }
.btn-copy.ok { border-color:var(--green); color:var(--green); background:rgba(0,200,83,.08); }
.btn-wa-btn { background: #25D366; color:white; box-shadow:0 4px 16px rgba(37,211,102,.25); }
.btn-wa-btn:active { opacity:.85; }
.btn-regen {
  width:100%; padding:13px;
  background: rgba(124,58,237,.1); border:1px solid rgba(124,58,237,.25); color:#a78bfa;
  border-radius:var(--rad-sm); cursor:pointer;
  font-family:'Archivo',sans-serif; font-size:13px; font-weight:700;
  display:flex; align-items:center; justify-content:center; gap:7px; transition:all .2s;
}
.btn-regen:active { background:rgba(124,58,237,.18); }

/* Empty state */
.empty {
  text-align:center; padding:48px 20px;
  background: var(--bg2); border:1px solid var(--border);
  border-radius:var(--rad);
}
.empty-icon { font-size:44px; opacity:.15; margin-bottom:12px; }
.empty p { font-size:13px; color:var(--muted); line-height:1.7; }
.empty strong { color:rgba(255,255,255,.35); font-weight:600; }

/* ── STICKY FAB ── */
.fab {
  position:fixed; bottom:0; left:0; right:0; z-index:50;
  background: linear-gradient(135deg, var(--r), #ff1a4a);
  color:white; border:none;
  padding: 20px 16px calc(20px + env(safe-area-inset-bottom));
  font-family:'Archivo Black',sans-serif;
  font-size:15px; letter-spacing:3px;
  cursor:pointer; transition:all .2s;
  box-shadow: 0 -4px 30px rgba(232,0,45,.4);
  display:flex; align-items:center; justify-content:center; gap:10px;
}
.fab:active { opacity:.85; }
.fab-arrow { font-size:18px; }

/* ── CAMERA OVERLAY ── */
.cam-overlay {
  display:none; position:fixed; inset:0;
  background: rgba(0,0,0,.97); z-index:999;
  flex-direction:column; align-items:center; justify-content:center;
  gap:20px; padding:20px;
}
.cam-overlay.show { display:flex; }
.cam-wrap {
  width:min(90vw,360px); border-radius:16px; overflow:hidden;
  position:relative; background:#000;
  box-shadow: 0 0 0 1px rgba(255,255,255,.1), 0 20px 60px rgba(0,0,0,.8);
}
#ocr-video { width:100%; display:block; max-height:55vh; object-fit:cover; }
#ocr-canvas { display:none; }
.cam-guide {
  position:absolute; inset:10px;
  border:2px solid rgba(232,0,45,.7); border-radius:10px;
  pointer-events:none;
}
.cam-corners::before, .cam-corners::after {
  content:''; position:absolute;
  width:20px; height:20px;
  border-color:var(--r); border-style:solid;
}
.cam-scan {
  position:absolute; left:10px; right:10px;
  height:1.5px;
  background: linear-gradient(90deg, transparent, var(--r), transparent);
  box-shadow: 0 0 8px var(--r);
  animation: scanLine 2.5s ease-in-out infinite;
}
@keyframes scanLine { 0%{top:10px;opacity:0} 10%{opacity:1} 90%{opacity:1} 100%{top:calc(100% - 11px);opacity:0} }
.cam-hint { font-size:12px; color:rgba(255,255,255,.45); text-align:center; max-width:280px; line-height:1.6; }
.cam-btns { display:flex; align-items:center; gap:14px; }
.cam-capture {
  width:68px; height:68px; border-radius:50%;
  background:white; color:#000; border:none;
  font-size:28px; cursor:pointer;
  display:flex; align-items:center; justify-content:center;
  box-shadow: 0 0 0 4px rgba(255,255,255,.15), 0 8px 30px rgba(0,0,0,.5);
  transition: transform .15s;
}
.cam-capture:active { transform:scale(.9); }
.cam-gallery, .cam-close {
  background:rgba(255,255,255,.08); color:rgba(255,255,255,.7);
  border:1px solid rgba(255,255,255,.15);
  border-radius:10px; padding:12px 18px;
  font-family:'Archivo',sans-serif; font-size:13px; font-weight:600;
  cursor:pointer; transition:all .15s;
}
.cam-gallery:active, .cam-close:active { background:rgba(255,255,255,.14); }
.cam-processing {
  display:none; position:absolute; inset:0;
  background:rgba(0,0,0,.8); border-radius:16px;
  flex-direction:column; align-items:center; justify-content:center; gap:14px;
}
.cam-processing.show { display:flex; }
.cam-processing p { color:var(--r); font-size:12px; font-weight:700; letter-spacing:2px; }
.cam-spinner {
  width:36px; height:36px;
  border:3px solid rgba(232,0,45,.2);
  border-top-color:var(--r);
  border-radius:50%; animation:spin .7s linear infinite;
}

/* ── ANIMATIONS ── */
@keyframes fadeUp { from{opacity:0;transform:translateY(20px)} to{opacity:1;transform:translateY(0)} }
.fade-up { animation: fadeUp .4s cubic-bezier(.22,1,.36,1) forwards; }
</style>
</head>
<body>

<header>
  <div class="logo">ELEKTRA</div>
  <span class="header-title">VENDEDOR PRO</span>
  <div class="header-dot"></div>
</header>

<main>

  <!-- SCANNER -->
  <div class="scanner-hero">
    <div class="scanner-label">Escáner OCR</div>
    <div class="scanner-sub">Fotografía <strong>"Datos de mi Cliente"</strong> y llena todo automático</div>
    <button class="btn-scan" onclick="abrirCamara()">
      <div class="scan-icon">📷</div>
      ESCANEAR PANTALLA
    </button>
    <input type="file" id="file-input" accept="image/*" style="display:none" onchange="procesarArchivo(event)">
    <div class="ocr-pill" id="ocr-pill">
      <div class="spin" id="ocr-spin" style="display:none"></div>
      <span id="ocr-txt"></span>
    </div>
  </div>

  <!-- CLIENTE -->
  <div class="card">
    <div class="card-body">
      <div class="section-title">Cliente</div>
      <div class="fields">
        <div class="field">
          <label>Nombre completo</label>
          <input type="text" id="nombre" placeholder="Ej. Marcos Vladimir" autocomplete="off">
          <div class="chips" id="chips"></div>
        </div>
        <div class="field">
          <label>Teléfono WhatsApp</label>
          <input type="tel" id="telefono" placeholder="10 dígitos" maxlength="15" inputmode="tel">
        </div>
      </div>
    </div>
  </div>

  <!-- CAPACIDAD -->
  <div class="card">
    <div class="card-body">
      <div class="section-title">Crédito disponible</div>
      <div class="cap-grid">
        <div class="cap-item">
          <div class="cap-label"><span class="cap-dot dot-mov"></span>Movilidad</div>
          <div class="pfx-wrap">
            <span class="pfx">$</span>
            <input type="number" id="cap-mov" placeholder="0" min="0" step="1" inputmode="numeric">
          </div>
        </div>
        <div class="cap-item">
          <div class="cap-label"><span class="cap-dot dot-hog"></span>Hogar</div>
          <div class="pfx-wrap">
            <span class="pfx">$</span>
            <input type="number" id="cap-hog" placeholder="0" min="0" step="1" inputmode="numeric">
          </div>
        </div>
        <div class="cap-item">
          <div class="cap-label"><span class="cap-dot dot-con"></span>Conectividad</div>
          <div class="pfx-wrap">
            <span class="pfx">$</span>
            <input type="number" id="cap-con" placeholder="0" min="0" step="1" inputmode="numeric">
          </div>
        </div>
        <div class="cap-item">
          <div class="cap-label"><span class="cap-dot dot-efe"></span>Efectivo</div>
          <div class="pfx-wrap">
            <span class="pfx">$</span>
            <input type="number" id="cap-efe" placeholder="0" min="0" step="1" inputmode="numeric">
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- FIRMANTE -->
  <div class="card">
    <div class="card-body">
      <div class="section-title">Vendedor</div>
      <div class="firmante-row">
        <div class="avatar">🧑‍💼</div>
        <div class="field" style="flex:1;margin:0">
          <label>Tu nombre</label>
          <input type="text" id="firmante" placeholder="Ej. Poot Cohuo" autocomplete="off">
        </div>
      </div>
    </div>
  </div>

  <!-- UBICACIÓN -->
  <a class="loc-card" href="https://maps.app.goo.gl/dMn2dhVJg2bq2bBi9" target="_blank">
    <div class="loc-icon">📍</div>
    <div class="loc-info">
      <div class="loc-name">Elektra Kalleres</div>
      <div class="loc-sub">Toca para abrir en Google Maps</div>
    </div>
    <div class="loc-arrow">›</div>
  </a>

  <!-- RESULTADO -->
  <div id="resultado">

    <div class="card fade-up">
      <div class="card-body">
        <div class="prods-header">
          <div class="section-title" style="margin:0">Productos sugeridos</div>
          <div class="prods-count" id="prods-count">0 opciones</div>
        </div>
        <div class="prod-scroll" id="prod-scroll"></div>
      </div>
    </div>

    <div class="card msg-card fade-up">
      <div class="msg-topbar">
        <div class="msg-wa-row">
          <div class="wa-icon">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="white"><path d="M17.472 14.382c-.297-.149-1.758-.867-2.03-.967-.273-.099-.471-.148-.67.15-.197.297-.767.966-.94 1.164-.173.199-.347.223-.644.075-.297-.15-1.255-.463-2.39-1.475-.883-.788-1.48-1.761-1.653-2.059-.173-.297-.018-.458.13-.606.134-.133.298-.347.446-.52.149-.174.198-.298.298-.497.099-.198.05-.371-.025-.52-.075-.149-.669-1.612-.916-2.207-.242-.579-.487-.5-.669-.51-.173-.008-.371-.01-.57-.01-.198 0-.52.074-.792.372-.272.297-1.04 1.016-1.04 2.479 0 1.462 1.065 2.875 1.213 3.074.149.198 2.096 3.2 5.077 4.487.709.306 1.262.489 1.694.625.712.227 1.36.195 1.871.118.571-.085 1.758-.719 2.006-1.413.248-.694.248-1.289.173-1.413-.074-.124-.272-.198-.57-.347m-5.421 7.403h-.004a9.87 9.87 0 01-5.031-1.378l-.361-.214-3.741.982.998-3.648-.235-.374a9.86 9.86 0 01-1.51-5.26c.001-5.45 4.436-9.884 9.888-9.884 2.64 0 5.122 1.03 6.988 2.898a9.825 9.825 0 012.893 6.994c-.003 5.45-4.437 9.884-9.885 9.884m8.413-18.297A11.815 11.815 0 0012.05 0C5.495 0 .16 5.335.157 11.892c0 2.096.547 4.142 1.588 5.945L.057 24l6.305-1.654a11.882 11.882 0 005.683 1.448h.005c6.554 0 11.89-5.335 11.893-11.893a11.821 11.821 0 00-3.48-8.413z"/></svg>
          </div>
          <span class="msg-label">Mensaje WhatsApp</span>
        </div>
        <span class="char-count" id="char-c"></span>
      </div>
      <div class="msg-body">
        <div class="msg-text" id="msg-text"></div>
      </div>
      <div class="msg-actions">
        <div class="actions-row">
          <button class="btn-act btn-copy" id="btn-copy" onclick="copiar()">📋 Copiar</button>
          <a class="btn-act btn-wa-btn" id="btn-wa" href="#" target="_blank">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M17.472 14.382c-.297-.149-1.758-.867-2.03-.967-.273-.099-.471-.148-.67.15-.197.297-.767.966-.94 1.164-.173.199-.347.223-.644.075-.297-.15-1.255-.463-2.39-1.475-.883-.788-1.48-1.761-1.653-2.059-.173-.297-.018-.458.13-.606.134-.133.298-.347.446-.52.149-.174.198-.298.298-.497.099-.198.05-.371-.025-.52-.075-.149-.669-1.612-.916-2.207-.242-.579-.487-.5-.669-.51-.173-.008-.371-.01-.57-.01-.198 0-.52.074-.792.372-.272.297-1.04 1.016-1.04 2.479 0 1.462 1.065 2.875 1.213 3.074.149.198 2.096 3.2 5.077 4.487.709.306 1.262.489 1.694.625.712.227 1.36.195 1.871.118.571-.085 1.758-.719 2.006-1.413.248-.694.248-1.289.173-1.413-.074-.124-.272-.198-.57-.347m-5.421 7.403h-.004a9.87 9.87 0 01-5.031-1.378l-.361-.214-3.741.982.998-3.648-.235-.374a9.86 9.86 0 01-1.51-5.26c.001-5.45 4.436-9.884 9.888-9.884 2.64 0 5.122 1.03 6.988 2.898a9.825 9.825 0 012.893 6.994c-.003 5.45-4.437 9.884-9.885 9.884m8.413-18.297A11.815 11.815 0 0012.05 0C5.495 0 .16 5.335.157 11.892c0 2.096.547 4.142 1.588 5.945L.057 24l6.305-1.654a11.882 11.882 0 005.683 1.448h.005c6.554 0 11.89-5.335 11.893-11.893a11.821 11.821 0 00-3.48-8.413z"/></svg>
            Enviar
          </a>
        </div>
        <button class="btn-regen" onclick="regen()">✦ Regenerar variante</button>
      </div>
    </div>

  </div>

  <!-- EMPTY -->
  <div class="empty" id="empty-state">
    <div class="empty-icon">💬</div>
    <p>Llena los datos del cliente<br>y toca <strong>Generar Mensaje</strong></p>
  </div>

</main>

<!-- FAB -->
<button class="fab" id="fab" onclick="generar()">
  GENERAR MENSAJE
  <span class="fab-arrow">↑</span>
</button>

<!-- CAMERA OVERLAY -->
<div class="cam-overlay" id="cam-overlay">
  <div class="cam-wrap">
    <video id="ocr-video" autoplay playsinline muted></video>
    <canvas id="ocr-canvas"></canvas>
    <div class="cam-guide"></div>
    <div class="cam-scan"></div>
    <div class="cam-processing" id="cam-processing">
      <div class="cam-spinner"></div>
      <p>PROCESANDO OCR...</p>
    </div>
  </div>
  <div style="font-size:12px;color:rgba(255,255,255,.4);text-align:center">
    Encuadra la pantalla <strong style="color:rgba(255,255,255,.6)">"Datos de mi Cliente"</strong>
  </div>
  <div class="cam-btns" id="cam-btns">
    <button class="cam-capture" onclick="capturar()">📷</button>
    <button class="cam-gallery" onclick="abrirGaleria()">Galería</button>
    <button class="cam-close" onclick="cerrarCamara()">✕ Cerrar</button>
  </div>
  <div class="cam-hint">Imagen procesada localmente · Sin internet · Sin costo</div>
</div>

<script>
// ═══════════════════════════════════════════
// CATÁLOGO
// ═══════════════════════════════════════════
const CAT = {
  movilidad:[
    {n:"Italika AT110 RT Azul",t:"Moto trabajo",a:120},
    {n:"Italika FT125 TS Roja",t:"Moto trabajo",a:160},
    {n:"Italika D125 Azul",t:"Motoneta",a:180},
    {n:"Italika FT150 TS",t:"Moto trabajo",a:220},
    {n:"Italika 125Z GPS",t:"Moto urbana",a:250},
    {n:"Motoneta WS150 Sport",t:"Motoneta",a:280},
    {n:"Italika Bit 150",t:"Motoneta",a:290},
    {n:"Italika 150Z GPS",t:"Moto GPS",a:320},
    {n:"Italika Vitalia 150",t:"Motoneta GPS",a:330},
    {n:"Italika FT200",t:"Moto trabajo",a:350},
    {n:"Italika RC250 Chopper",t:"Chopper",a:400},
    {n:"Italika Modena 175",t:"Motoneta GPS",a:420},
    {n:"Italika Spitfire 250",t:"Cafe Racer",a:450},
    {n:"Italika 250Z GPS",t:"Deportiva GPS",a:480},
    {n:"Italika RT 250 GPS",t:"Deportiva GPS",a:510},
    {n:"Italika FT250 GTS",t:"Trabajo GPS",a:540},
    {n:"Italika DM300",t:"Moto GPS",a:600},
    {n:"Italika Firebird 300",t:"Moto GPS",a:650},
    {n:"Italika TC 300",t:"Chopper",a:700},
    {n:"Italika Vort-X 300",t:"Deportiva",a:800},
  ],
  hogar:[
    {n:"Microondas Daewoo 1.1p",t:"Cocina",a:80},
    {n:"Colchon Restonic Comfort",t:"Descanso",a:130},
    {n:"Lavadora HKPRO 11Kg",t:"Linea blanca",a:170},
    {n:'Xiaomi TV 43" Full HD',t:"Pantalla",a:200},
    {n:'Hisense 50" QLED 4K',t:"Pantalla",a:260},
    {n:'Samsung 58" Crystal 4K',t:"Pantalla",a:310},
    {n:"Estufa Mabe 50cm",t:"Cocina",a:340},
    {n:"Refri Mabe 11p Black SS",t:"Refrigerador",a:380},
    {n:'HKPRO Roku TV 65" 4K',t:"Pantalla",a:420},
    {n:'LG 65" UHD 4K AI',t:"Pantalla",a:480},
    {n:"Lavadora Mabe 19kg",t:"Linea blanca",a:520},
    {n:"Refri Mabe 482L Inox",t:"Refrigerador",a:600},
    {n:"Lavadora Whirlpool 22Kg",t:"Linea blanca",a:680},
    {n:'Hisense 75" 4K Smart',t:"Pantalla",a:750},
    {n:'LG 86" UHD 4K AI',t:"Pantalla",a:950},
  ],
  conectividad:[
    {n:"Xiaomi Redmi 14C 128GB",t:"Smartphone",a:100},
    {n:"Motorola Moto G15 256GB",t:"Smartphone",a:130},
    {n:"Xiaomi Redmi Note 15",t:"Smartphone",a:170},
    {n:"Samsung Galaxy A16",t:"Smartphone",a:200},
    {n:"OPPO Reno 14F 5G",t:"Smartphone",a:240},
    {n:"Motorola Edge 60 Fusion",t:"Smartphone",a:280},
    {n:"Samsung Galaxy A56",t:"Smartphone",a:320},
    {n:"Xiaomi Redmi Note 15 Pro 5G",t:"Smartphone",a:360},
    {n:"Google Pixel 10 128GB",t:"Smartphone",a:400},
    {n:"Samsung Galaxy S24 FE 5G",t:"Smartphone",a:440},
    {n:"iPhone 15 128GB",t:"iPhone",a:520},
    {n:"Honor V3 512GB",t:"Smartphone",a:570},
    {n:"Samsung Galaxy Tab S10",t:"Tablet",a:620},
    {n:"iPhone 17 Pro 256GB",t:"iPhone",a:750},
    {n:"iPhone 17 Pro Max 256GB",t:"iPhone",a:900},
  ],
  efectivo:[
    {n:"$500",t:"Efectivo",a:120},
    {n:"$1,000",t:"Efectivo",a:220},
    {n:"$2,000",t:"Efectivo",a:380},
    {n:"$3,500",t:"Efectivo",a:550},
    {n:"$5,000",t:"Efectivo",a:750},
    {n:"$8,000",t:"Efectivo",a:1050},
  ]
};
const MAPS = "https://maps.app.goo.gl/dMn2dhVJg2bq2bBi9";
const $    = id => document.getElementById(id);

function mejor(cat, cap) {
  const ok = cat.filter(p => p.a <= cap);
  return ok.length ? ok.reduce((b,p) => p.a > b.a ? p : b) : null;
}

// ═══════════════════════════════════════════
// OCR
// ═══════════════════════════════════════════
function setPill(estado, txt) {
  const p = $('ocr-pill');
  $('ocr-spin').style.display = estado==='loading' ? 'block' : 'none';
  p.className = `ocr-pill show ${estado}`;
  $('ocr-txt').textContent = txt;
}

async function procesarImagen(blob) {
  setPill('loading', 'Procesando con EasyOCR…');
  try {
    const b64 = await new Promise((res, rej) => {
      const r = new FileReader();
      r.onload  = () => res(r.result.split(',')[1]);
      r.onerror = rej;
      r.readAsDataURL(blob);
    });
    const resp = await fetch('/ocr', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({imagen: b64})
    });
    const json = await resp.json();
    if (!json.ok) throw new Error(json.error || 'Error');
    aplicarDatos(json.datos);
    const campos = [
      json.datos.nombre         && 'Nombre',
      json.datos.telefono       && 'Tel.',
      json.datos.capMovilidad   && 'Movilidad',
      json.datos.capHogar       && 'Hogar',
      json.datos.capConectividad && 'Conectividad',
      json.datos.capEfectivo    && 'Efectivo',
    ].filter(Boolean);
    if (campos.length) setPill('success', '✓ ' + campos.join(' · '));
    else setPill('error', 'No se detectaron datos. Mejor iluminación y enfoque.');
  } catch(e) {
    setPill('error', 'Error: ' + e.message);
  }
}

function aplicarDatos(d) {
  if (d.nombre)   $('nombre').value = d.nombre;
  if (d.telefono) {
    const t = String(d.telefono).replace(/\D/g,'').slice(0,10);
    if (t.length >= 8) $('telefono').value = t;
  }
  if (d.capMovilidad   > 0) $('cap-mov').value = d.capMovilidad;
  if (d.capHogar       > 0) $('cap-hog').value = d.capHogar;
  if (d.capConectividad > 0) $('cap-con').value = d.capConectividad;
  if (d.capEfectivo    > 0) $('cap-efe').value = d.capEfectivo;
}

// ── Cámara
let stream = null;
async function abrirCamara() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video:{facingMode:{ideal:'environment'}, width:{ideal:1920}}
    });
    $('ocr-video').srcObject = stream;
    $('cam-btns').style.display = 'flex';
    $('cam-overlay').classList.add('show');
  } catch { abrirGaleria(); }
}
function cerrarCamara() {
  $('cam-overlay').classList.remove('show');
  $('cam-processing').classList.remove('show');
  if (stream) { stream.getTracks().forEach(t=>t.stop()); stream=null; }
}
function capturar() {
  const v=$('ocr-video'), c=$('ocr-canvas');
  c.width=v.videoWidth; c.height=v.videoHeight;
  c.getContext('2d').drawImage(v,0,0);
  $('cam-btns').style.display='none';
  $('cam-processing').classList.add('show');
  c.toBlob(blob=>{ cerrarCamara(); procesarImagen(blob); }, 'image/jpeg', .93);
}
function abrirGaleria() { cerrarCamara(); $('file-input').click(); }
function procesarArchivo(e) {
  const f=e.target.files[0]; if(!f) return;
  procesarImagen(f); e.target.value='';
}

// ═══════════════════════════════════════════
// GENERAR MENSAJE
// ═══════════════════════════════════════════
let lastData = null;

function generar() {
  const nombre   = $('nombre').value.trim();
  const capMov   = parseFloat($('cap-mov').value)||0;
  const capHog   = parseFloat($('cap-hog').value)||0;
  const capCon   = parseFloat($('cap-con').value)||0;
  const capEfe   = parseFloat($('cap-efe').value)||0;
  const firmante = $('firmante').value.trim() || 'tu asesor';
  const telefono = $('telefono').value.replace(/\D/g,'');

  if (!nombre) { alert('Ingresa el nombre del cliente.'); $('nombre').focus(); return; }

  const prods = {
    moto:         mejor(CAT.movilidad,    capMov),
    hogar:        mejor(CAT.hogar,        capHog),
    conectividad: mejor(CAT.conectividad, capCon),
    efectivo:     mejor(CAT.efectivo,     capEfe),
  };
  lastData = { nombre, prods, firmante, telefono };

  $('empty-state').style.display = 'none';
  const res = $('resultado');
  res.style.display = 'flex';
  res.style.flexDirection = 'column';

  renderProds(prods);
  const msg = generarMensaje(lastData);
  mostrarMsg(msg, telefono);
  guardarNombre(nombre);
}

function regen() {
  if (!lastData) return;
  mostrarMsg(generarMensaje(lastData), lastData.telefono);
}

function mostrarMsg(msg, tel) {
  const el = $('msg-text');
  el.textContent = msg;
  el.classList.add('show');
  $('char-c').textContent = msg.length + ' car.';
  const num = tel.length >= 10 ? (tel.startsWith('52') ? tel : '52'+tel) : '';
  $('btn-wa').href = num
    ? `https://wa.me/${num}?text=${encodeURIComponent(msg)}`
    : `https://wa.me/?text=${encodeURIComponent(msg)}`;
}

function generarMensaje({ nombre, prods, firmante }) {
  const pn  = nombre.split(' ')[0];
  const idx = Math.floor(Math.random() * 3);

  const saludos = [
    `Hola ${pn}, buen día.`,
    `Buenas tardes ${pn}, espero que esté bien.`,
    `Hola ${pn}, ¿cómo está? Espero que esté teniendo un buen día.`,
  ];
  const intros = [
    `Le escribe *${firmante}* de *Elektra Kalleres*. Revisé su expediente y tiene *crédito disponible activo* en varias categorías, algo que no todos los clientes tienen al mismo tiempo.`,
    `Soy *${firmante}* de *Elektra Kalleres*. Revisé su perfil hoy y me da gusto informarle que cuenta con *crédito disponible* en diferentes categorías. No quería que esta oportunidad pasara sin avisarle.`,
    `Le contacta *${firmante}* de *Elektra Kalleres*. Estuve revisando su cuenta y tiene *crédito autorizado* en varias categorías. Son condiciones que no siempre están disponibles, por eso quise avisarle.`,
  ];
  const cierres = [
    `Los montos y condiciones completas se los doy aquí o directamente en sucursal. Este tipo de disponibilidad puede cambiar, me gustaría que lo aprovechara.`,
    `Con gusto le doy todos los detalles aquí o puede pasar a la sucursal cuando le quede bien. Vale la pena que lo vea pronto.`,
    `Aquí estoy para cualquier duda o si quiere pasar a la sucursal a conocer todo. Le recomiendo no dejarlo pasar mucho tiempo.`,
  ];

  const lineas = [saludos[idx], '', intros[idx], '', 'Esto es lo que podría llevarse *sin dar ningún enganche*:', ''];

  const cats = [
    [prods.moto,         false],
    [prods.hogar,        false],
    [prods.conectividad, false],
    [prods.efectivo,     true],
  ];
  cats.forEach(([prod, esEfectivo]) => {
    if (!prod) return;
    const label = esEfectivo ? `Préstamo en efectivo de ${prod.n}` : prod.n;
    lineas.push(`• *${label}*`);
  });

  lineas.push('', cierres[idx], '', 'Puede visitarnos cuando guste 👇', MAPS, '', `*${firmante}*`, 'Elektra Kalleres');
  return lineas.join('\n');
}

// ═══════════════════════════════════════════
// RENDER PRODUCTOS
// ═══════════════════════════════════════════
const PROD_CFG = {
  moto:        {label:'MOVILIDAD', top:true},
  hogar:       {label:'HOGAR',     top:false},
  conectividad:{label:'CONECTIVIDAD',top:false},
  efectivo:    {label:'EFECTIVO',  top:false},
};

function renderProds(prods) {
  const scroll = $('prod-scroll');
  scroll.innerHTML = '';
  let count = 0;

  Object.entries(prods).forEach(([k,p]) => {
    if (!p) return; count++;
    const {label,top} = PROD_CFG[k];
    const c = document.createElement('div');
    c.className = `prod-card${top?' top':''}`;
    c.innerHTML = `
      ${top ? '<div class="prod-badge badge-gold">⭐ ESTRELLA</div>' : ''}
      <div class="prod-cat">${label}</div>
      <div class="prod-name">${p.n}</div>
      <div class="prod-type">${p.t}</div>`;
    scroll.appendChild(c);
  });

  // Bonus card
  const b = document.createElement('div');
  b.className = 'prod-card bonus';
  b.innerHTML = `
    <div class="prod-badge badge-free">SIN COSTO</div>
    <div class="prod-cat">VENTAJA</div>
    <div class="prod-name">$0 de Enganche</div>
    <div class="prod-type">Aparta hoy mismo</div>`;
  scroll.appendChild(b);

  $('prods-count').textContent = count + (count===1?' opción':' opciones');
}

// ═══════════════════════════════════════════
// HISTORIAL / UTILS
// ═══════════════════════════════════════════
function guardarNombre(n) {
  let h = JSON.parse(sessionStorage.getItem('h')||'[]');
  if (!h.includes(n)) { h=[n,...h].slice(0,5); sessionStorage.setItem('h',JSON.stringify(h)); }
  renderChips();
}
function renderChips() {
  const h = JSON.parse(sessionStorage.getItem('h')||'[]');
  const c = $('chips'); c.innerHTML='';
  h.forEach(n => {
    const b = document.createElement('button');
    b.className='chip'; b.textContent=n;
    b.onclick=()=>{ $('nombre').value=n; };
    c.appendChild(b);
  });
}
function copiar() {
  const txt=$('msg-text').textContent; if(!txt) return;
  const ok=()=>{
    const b=$('btn-copy'); b.textContent='✓ Copiado'; b.classList.add('ok');
    setTimeout(()=>{ b.textContent='📋 Copiar'; b.classList.remove('ok'); },2000);
  };
  navigator.clipboard ? navigator.clipboard.writeText(txt).then(ok) : (()=>{
    const ta=document.createElement('textarea'); ta.value=txt;
    document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); document.body.removeChild(ta); ok();
  })();
}
document.addEventListener('keydown', e => {
  if (e.key==='Enter' && !e.shiftKey && document.activeElement.tagName==='INPUT') generar();
});
renderChips();
</script>
</body>
</html>"""


@app.route('/')
def index():
    return render_template_string(HTML)

if __name__ == '__main__':
    print("\n🚀 Elektra Vendedor Pro corriendo en http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)