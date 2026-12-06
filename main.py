"""
Sistema de detección y evaluación de ejercicios físicos con una MLP desde cero.

Uso:
  python main.py analizar                              # resumen del JSON de etiquetas
  python main.py extraer  --ejercicio saltos_tijera    # videos -> datasets/ejercicio_1.json
  python main.py analizar --rom                        # verifica la regla arms_rom/legs_rom
  python main.py entrenar                              # entrena + gráficas + evaluación
  python main.py evaluar                               # vuelve a evaluar el modelo guardado
  python main.py camara                                # detección en tiempo real
  python main.py camara --fuente datasets/videos/saltos_tijera/00228434.mp4
"""
import argparse
import sys
from collections import Counter

from src import config


def cmd_analizar(args):
    from src.data_loader import available_slots, label_summary, load_labels_json, rom_report
    records = load_labels_json(args.etiquetas)
    print(f"Registros en {args.etiquetas}: {len(records)}")
    print("Campos:", sorted(records[0].keys()))
    by_ex = Counter(r["ejercicio"] for r in records)
    for ex, n in by_ex.most_common():
        print(f"\n== {ex}: {n} videos")
        sub = Counter(l.split(" - ")[0] for r in records if r["ejercicio"] == ex for l in r["labels"])
        print("   variantes:", dict(sub.most_common(6)))
        if ex in config.EXERCISES:
            s = label_summary(records, ex)
            for k in sorted(s):
                print(f"   {k[0]:5s} {k[1]:10s} {s[k]}")
    if args.rom:
        if "ejercicio_1" not in available_slots():
            sys.exit("Primero ejecuta: python main.py extraer --ejercicio saltos_tijera")
        print()
        rom_report("ejercicio_1")


def cmd_extraer(args):
    from src.build_dataset import build
    build(args.ejercicio, videos_dir=args.videos, labels_json=args.etiquetas,
          limit=args.limite, overwrite=args.sobrescribir)


def cmd_agregar(args):
    from src.add_exercise import add_exercise
    add_exercise(args.ejercicio, args.nombre, args.carpeta, test_fraction=args.test)


def cmd_entrenar(args):
    from src.train import train
    train(hidden=args.ocultas, epochs=args.epocas, lr=args.lr, batch_size=args.lote,
          dropout=args.dropout, l2=args.l2)


def cmd_evaluar(args):
    from src.evaluate import evaluate
    evaluate()


def cmd_camara(args):
    from src.camera import run
    src = args.fuente
    if src is None:
        src = config.CAMERA_INDEX
    elif src.isdigit():
        src = int(src)
    mirror = False if args.sin_espejo else None
    run(source=src, mirror=mirror)


def main():
    p = argparse.ArgumentParser(description="Detector de ejercicios con MLP desde cero")
    sp = p.add_subparsers(dest="comando", required=True)

    a = sp.add_parser("analizar", help="Analiza el JSON de etiquetas")
    a.add_argument("--etiquetas", default=config.LABELS_JSON)
    a.add_argument("--rom", action="store_true", help="Verifica arms_rom/legs_rom con los landmarks")
    a.set_defaults(func=cmd_analizar)

    e = sp.add_parser("extraer", help="Extrae landmarks de los videos con MediaPipe")
    e.add_argument("--ejercicio", required=True, choices=list(config.EXERCISES))
    e.add_argument("--videos", default=None, help=f"Carpeta de videos (por defecto {config.VIDEOS_DIR})")
    e.add_argument("--etiquetas", default=config.LABELS_JSON)
    e.add_argument("--limite", type=int, default=None, help="Procesar solo N videos (prueba rápida)")
    e.add_argument("--sobrescribir", action="store_true", help="Empezar de cero en vez de reanudar")
    e.set_defaults(func=cmd_extraer)

    g = sp.add_parser("agregar", help="Agrega un ejercicio nuevo con tus videos (bien/mal)")
    g.add_argument("--ejercicio", required=True)
    g.add_argument("--nombre", required=True)
    g.add_argument("--carpeta", required=True)
    g.add_argument("--test", type=float, default=0.2)
    g.set_defaults(func=cmd_agregar)

    t = sp.add_parser("entrenar", help="Entrena la MLP")
    t.add_argument("--ocultas", type=int, nargs="+", default=config.HIDDEN_LAYERS)
    t.add_argument("--epocas", type=int, default=config.EPOCHS)
    t.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    t.add_argument("--lote", type=int, default=config.BATCH_SIZE)
    t.add_argument("--dropout", type=float, default=config.DROPOUT)
    t.add_argument("--l2", type=float, default=config.L2_LAMBDA)
    t.set_defaults(func=cmd_entrenar)

    v = sp.add_parser("evaluar", help="Evalúa el modelo guardado")
    v.set_defaults(func=cmd_evaluar)

    c = sp.add_parser("camara", help="Detección en tiempo real")
    c.add_argument("--fuente", default=None, help="Índice de cámara (0, 1, ...) o ruta de un video")
    c.add_argument("--sin-espejo", action="store_true")
    c.set_defaults(func=cmd_camara)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
