# K-MODA Marketing Mix Modeling

Proyecto de base de datos, auditoría y preparación para un caso real de Marketing Mix Modeling (MMM) de K-MODA.

Esta entrega cubre solo la **fase 1: auditoría y preparación del proyecto**. No entrena modelos, no construye una app final y no prepara una presentación ejecutiva. El objetivo es validar que la base de datos es trazable, coherente y apta para construir después un MMM serio.

## Fuente de datos

La fuente única de esta fase es:

```text
out_csv_final (2)/
```

CSV esperados:

- `calendario_ciudad.csv`
- `clientes.csv`
- `inversion_medios_semanal.csv`
- `pedidos.csv`
- `productos.csv`
- `trafico_tienda_web_diario.csv`
- `ventas_lineas.csv`

Los datos no se modifican en origen. La carpeta `data/raw/` queda preparada para una futura política de ingesta, pero los scripts apuntan por defecto a `out_csv_final (2)/` para respetar la instrucción de usar exclusivamente los CSV actuales.

## Estructura

```text
data/
  raw/
  processed/
notebooks/
src/
  data/
  features/
  models/
  utils/
reports/
outputs/
  audit/
  processed/
```

## Ejecución

Desde la raíz del proyecto:

```bash
python src/data/data_audit.py --data-dir "out_csv_final (2)"
```

Si `python` no está en el `PATH`, ejecuta el mismo comando con la ruta completa al intérprete disponible.

Salidas principales:

- `reports/auditoria_inicial.md`
- `outputs/audit/perfil_archivos.csv`
- `outputs/audit/columnas_tipos_nulos.csv`
- `outputs/audit/incidencias_detectadas.csv`
- `outputs/audit/inventario_ciudades.csv`

Para construir datasets maestros preliminares, sin modelar:

```bash
python src/data/build_master_dataset.py --data-dir "out_csv_final (2)"
```

Salidas:

- `data/processed/master_diario_preliminar.csv`
- `data/processed/master_mmm_semanal_preliminar.csv`
- `outputs/processed/build_master_summary.json`

## Decisión técnica de fase 1

La variable dependiente recomendada para el MMM será la venta neta sin IVA agregada por ciudad y tiempo. La auditoría valida esta decisión mediante reconciliación entre `ventas_lineas.csv` y `pedidos.csv`.

La granularidad recomendada para el modelo será **semanal por ciudad**, porque la inversión de medios ya llega semanalizada y porque un MMM suele necesitar estabilizar ruido diario y modelar adstock/saturación. La tabla diaria se conserva como capa de QA y preparación.

## Alcance explícito

Incluido:

- Perfilado de los 7 CSV.
- Validación de claves candidatas y relaciones lógicas.
- Confirmación del dominio geográfico.
- Revisión de ventas netas, descuentos, IVA y agregación transaccional.
- Preparación inicial para unir calendario, tráfico e inversión.
- Reportes reproducibles.

No incluido todavía:

- Entrenamiento del modelo MMM.
- Optimización presupuestaria.
- Simulador/app.
- Presentación ejecutiva final.
