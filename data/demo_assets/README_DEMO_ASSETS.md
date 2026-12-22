# data/demo_assets/

Assets de demostración limpios y reproducibles para la demo pública de
VetDana. **Ningún archivo de esta carpeta contiene datos personales.**

## Qué debe haber aquí y cómo generarlo

### 1. Oxford-IIIT Pet Dataset (CC BY-SA 4.0)

Descargador reproducible (una sola orden, sin APIs privadas):

```bash
# desde la raiz del repo vetdana/:
python scripts/download_oxford_iiit.py   # Fase B (pendiente de script)
```

Mientras el script no esté, la descarga manual oficial es:

1. `https://www.robots.ox.ac.uk/~vgg/data/pets/` (ficha oficial,
   licencia CC BY-SA 4.0).
2. `https://pet-datasets.s3.amazonaws.com/pets.zip` (mirror S3 del autor,
  /images + annotations, ~800 MB).
3. Descomprimir **solo** `test/trims*.zip` o los `.tar.gz` de imágenes en
   `data/raw/` (bloqueada por git) y generar aquí miniaturas públicas.

### 2. Muestras sintéticas

Si solo se necesitan imágenes de relleno para la demo (bancos de breed
sin foto real), generar con `src/data/make_demo_thumbs.py` (Fase B):
gradientes + formas + texto de breed; nunca fotos scraped.

## Regla

Todo lo que se suba aquí debe poder rastrearse a una fuente con licencia
CC BY, CC BY-SA, CC0 o Apache-2.0, con atribución en
`THIRD_PARTY_NOTICES.md`.
