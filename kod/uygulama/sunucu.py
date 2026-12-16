"""
Demo web uygulaması (yalnızca Python standart kütüphanesi + proje kodu).

  python sunucu.py            ->  http://127.0.0.1:8765

GET  /             arayüz
GET  /api/durum    hangi modeller eğitilmiş + değerlendirme raporu
POST /api/isle     {"goruntu": dataURL, "ekler": [dataURL], "profil": dataURL(.npz),
                    "fnum": [..], "yaricap": [..], "hepsi": bool}
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURASI)
import yontemler as YT  # noqa: E402

PORT = int(os.environ.get("PORT", 8765))
MAX_ISTEK = 60 * 1024 * 1024


def _veri(data_url):
    return base64.b64decode(data_url.split(",", 1)[1] if "," in data_url else data_url)


def resim_coz(data_url):
    img = cv2.imdecode(np.frombuffer(_veri(data_url), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Resim çözülemedi (desteklenen: JPG, PNG, BMP, TIFF, WEBP).")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def png_url(img, harita=False):
    a = np.asarray(img, np.float32)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if harita and a.ndim == 2:
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6)
        a = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    else:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


class Isleyici(BaseHTTPRequestHandler):
    def _gonder(self, kod, govde, tur="application/json; charset=utf-8"):
        b = govde if isinstance(govde, bytes) else json.dumps(govde, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *args):
        sys.stderr.write("[sunucu] " + fmt % args + "\n")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(BURASI, "arayuz.html"), "rb") as f:
                return self._gonder(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/api/durum":
            return self._gonder(200, YT.durum())
        self._gonder(404, {"hata": "bulunamadı"})

    def do_POST(self):
        if self.path != "/api/isle":
            return self._gonder(404, {"hata": "bulunamadı"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_ISTEK:
            return self._gonder(413, {"hata": "İstek boş ya da çok büyük (en fazla 60 MB)."})
        try:
            istek = json.loads(self.rfile.read(n))
            img = resim_coz(istek["goruntu"])
            ekler = [resim_coz(e) for e in istek.get("ekler") or []]
            profil = None
            if istek.get("profil"):
                d = np.load(io.BytesIO(_veri(istek["profil"])), allow_pickle=False)
                profil = (d["a"], d["b"])
            fnum = [float(x) for x in istek.get("fnum") or []]
            yaricap = [float(x) for x in istek.get("yaricap") or []]
            s = YT.isle(img, ekler, profil, fnum, yaricap, bool(istek.get("hepsi")))
        except Exception as e:                                     # noqa: BLE001
            traceback.print_exc()
            return self._gonder(400, {"hata": str(e)})
        for y in s["yontemler"]:
            if "sonuc" in y:
                y["sonuc"] = png_url(y["sonuc"])
                y["haritalar"] = {k: png_url(v, harita=True) for k, v in (y.get("haritalar") or {}).items()}
        s["girdi"] = png_url(s["girdi"])
        s["boyut"] = list(img.shape[:2])
        self._gonder(200, s)


def main():
    print(f"Demo uygulaması: http://127.0.0.1:{PORT}  (durdurmak için Ctrl+C)", flush=True)
    print("Model durumu:", YT.durum()["hazir"], flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici).serve_forever()


if __name__ == "__main__":
    main()
