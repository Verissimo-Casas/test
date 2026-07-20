"""
Marca vários conjuntos de 4 pontos com o mouse sobre uma imagem. Cada conjunto forma:

    A --- B --- C
          |
          D

Onde B é a junção, ligada a A, C (linha reta) e a D (ramo lateral), com linhas
pontilhadas. Um novo conjunto começa automaticamente assim que o anterior
completar 4 pontos. Cada conjunto é nomeado POSTO 1, POSTO 2, ..., POSTO N
conforme a ordem em que é criado (o nome aparece no ponto B / junção).

Uso (editar pontos em uma imagem):
    python desenhar_estrutura_y.py --image imagens/Tack1.png
    python desenhar_estrutura_y.py --image imagens/Tack1.png --points imagens/Tack1_y_pontos.json

Uso (aplicar pontos já salvos em um vídeo, gera vídeo anotado):
    python desenhar_estrutura_y.py --video videos/20260718_122815_2.mp4 --points imagens/Tack1_y_pontos.json

Uso (juntando com um modelo YOLO-pose, desenha esqueleto + estrutura no mesmo vídeo):
    pip install ultralytics
    python desenhar_estrutura_y.py --video videos/20260718_122815_2.mp4 \
        --points imagens/Tack1_y_pontos.json --pose-model model/yolo26m-pose.pt

Controles na janela (modo --image):
    clique esquerdo perto de um ponto  -> arrasta esse ponto (segure e mova o mouse)
    clique esquerdo em área vazia      -> adiciona o próximo ponto (preenche o
                                          primeiro slot livre: do conjunto em
                                          andamento, de um conjunto com ponto
                                          apagado, ou inicia um conjunto novo)
    clique direito perto de um ponto   -> apaga só aquele ponto (o conjunto fica
                                          com um "buraco" que pode ser
                                          preenchido de novo depois)
    d                                  -> apaga o conjunto inteiro mais próximo
                                          do cursor
    r                                  -> reinicia (apaga todos os conjuntos)
    s                                  -> salva pontos (JSON) + imagem anotada e encerra
                                          (exige que todo conjunto tenha os 4 pontos)
    q / ESC                            -> sai sem salvar
"""

import argparse
import json
import math
import os

import cv2

POINT_NAMES = ["A", "B", "C", "D"]
CONNECTIONS = [(0, 1), (1, 2), (1, 3)]  # A-B, B-C, B-D
JUNCTION_INDEX = 1  # B

JUNCTION_COLOR = (0, 0, 255)      # vermelho (BGR) - ponto B
TIP_COLOR = (0, 255, 0)           # verde - pontos A, C, D
DRAG_COLOR = (0, 220, 255)        # amarelo, ponto sendo arrastado
LINE_COLOR = (255, 200, 0)        # azul claro
POINT_RADIUS = 6
HIT_RADIUS = 12                   # distância máxima para "pegar"/apagar um ponto
GROUP_DELETE_RADIUS = 40          # distância máxima para localizar o conjunto com 'd'
DOT_GAP = 10                      # espaçamento entre os pontinhos da linha tracejada
WINDOW_NAME = "Estrutura A-B-C / B-D - clique/arraste/apague os pontos"

HELP_LINES = [
    "Atalhos",
    "Clique esq: adicionar / mover ponto",
    "Clique dir: apagar ponto",
    "d: apagar conjunto sob o cursor",
    "r: reiniciar tudo",
    "s: salvar e sair",
    "q / ESC: sair sem salvar",
]
HELP_FONT = cv2.FONT_HERSHEY_SIMPLEX
HELP_SCALE = 0.45
HELP_THICKNESS = 1
HELP_LINE_HEIGHT = 20
HELP_PADDING = 10
HELP_MARGIN = 10
HELP_BG_ALPHA = 0.6


def load_groups(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    groups = []
    for entry in data:
        pts = [tuple(entry[name]) if entry.get(name) is not None else None for name in POINT_NAMES]
        groups.append(pts)
    return groups


def save_groups(path, groups):
    data = []
    for gi, points in enumerate(groups):
        entry = {"posto": f"POSTO {gi + 1}"}
        for name, p in zip(POINT_NAMES, points):
            entry[name] = list(p) if p is not None else None
        data.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def draw_dotted_line(img, pt1, pt2, color, radius=2, gap=DOT_GAP):
    dist = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    if dist < 1:
        return
    steps = max(int(dist // gap), 1)
    for i in range(steps + 1):
        t = i / steps
        x = int(round(pt1[0] + (pt2[0] - pt1[0]) * t))
        y = int(round(pt1[1] + (pt2[1] - pt1[1]) * t))
        cv2.circle(img, (x, y), radius, color, -1)


def draw_structure(img, groups, drag_hit=None):
    """Desenha todos os conjuntos (A,B,C,D) e seus ramos pontilhados A-B, B-C, B-D."""
    out = img.copy()

    for gi, points in enumerate(groups):
        for i, j in CONNECTIONS:
            if points[i] is not None and points[j] is not None:
                draw_dotted_line(out, points[i], points[j], LINE_COLOR)

        for pi, p in enumerate(points):
            if p is None:
                continue
            if drag_hit == (gi, pi):
                color = DRAG_COLOR
            elif pi == JUNCTION_INDEX:
                color = JUNCTION_COLOR
            else:
                color = TIP_COLOR
            cv2.circle(out, p, POINT_RADIUS, color, -1)
            label = f"POSTO {gi + 1}" if pi == JUNCTION_INDEX else POINT_NAMES[pi]
            cv2.putText(out, label, (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return out


def draw_help_menu(img, lines=HELP_LINES):
    """Desenha um menu com os atalhos no canto superior direito, sobre uma caixa semitransparente."""
    text_widths = [cv2.getTextSize(line, HELP_FONT, HELP_SCALE, HELP_THICKNESS)[0][0] for line in lines]
    box_w = max(text_widths) + HELP_PADDING * 2
    box_h = HELP_LINE_HEIGHT * len(lines) + HELP_PADDING * 2

    x0 = img.shape[1] - box_w - HELP_MARGIN
    y0 = HELP_MARGIN
    x1 = x0 + box_w
    y1 = y0 + box_h

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, HELP_BG_ALPHA, img, 1 - HELP_BG_ALPHA, 0)

    for i, line in enumerate(lines):
        color = (0, 220, 255) if i == 0 else (255, 255, 255)
        ty = y0 + HELP_PADDING + HELP_LINE_HEIGHT * i + 14
        cv2.putText(out, line, (x0 + HELP_PADDING, ty), HELP_FONT, HELP_SCALE, color, HELP_THICKNESS, cv2.LINE_AA)

    return out


def find_point_near(groups, x, y, radius=HIT_RADIUS):
    best, best_d = None, radius
    for gi, points in enumerate(groups):
        for pi, p in enumerate(points):
            if p is None:
                continue
            d = math.hypot(p[0] - x, p[1] - y)
            if d <= best_d:
                best, best_d = (gi, pi), d
    return best


def first_free_slot(groups):
    """Prioriza terminar o conjunto em andamento; senão reaproveita buracos; senão cria um novo."""
    if groups and None in groups[-1]:
        return len(groups) - 1, groups[-1].index(None)
    for gi, points in enumerate(groups):
        if None in points:
            return gi, points.index(None)
    return None


def load_pose_model(path):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Para usar --pose-model instale o ultralytics: pip install ultralytics"
        ) from exc
    return YOLO(path)


def process_video(video_path, groups, output_path, pose_model=None):
    """Aplica a estrutura (pontos já salvos) em cada frame do vídeo e grava o resultado.

    Se pose_model for informado, primeiro desenha o esqueleto/keypoints da(s)
    pessoa(s) detectada(s) (via YOLO-pose) e depois a estrutura A-B-C/B-D por cima,
    apenas como overlay conjunto (sem nenhuma lógica de proximidade entre os dois).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    show_window = bool(os.environ.get("DISPLAY"))
    if show_window:
        cv2.namedWindow(WINDOW_NAME)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if pose_model is not None:
            result = pose_model(frame, verbose=False)[0]
            frame = result.plot()

        annotated = draw_structure(frame, groups)
        writer.write(annotated)

        if show_window:
            cv2.imshow(WINDOW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("Interrompido pelo usuário.")
                break

        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == total:
            print(f"Processando frame {frame_idx}/{total}")

    cap.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()
    print(f"Vídeo anotado salvo em {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=None, help="Caminho da imagem de entrada (modo edição)")
    parser.add_argument("--video", default=None,
                         help="Caminho do vídeo de entrada (aplica pontos já salvos, sem edição)")
    parser.add_argument("--points", default=None,
                         help="JSON com conjuntos já definidos")
    parser.add_argument("--output", default=None,
                         help="Caminho de saída (padrão: <entrada>_y.<ext>)")
    parser.add_argument("--pose-model", default=None,
                         help="Caminho do modelo YOLO-pose (.pt) para desenhar o esqueleto "
                              "da pessoa junto com a estrutura (requer: pip install ultralytics)")
    args = parser.parse_args()

    if not args.image and not args.video:
        parser.error("Informe --image (editar pontos) ou --video (aplicar pontos salvos)")

    if args.video:
        if not args.points:
            parser.error("--video exige --points com um JSON de pontos já salvo")
        groups = load_groups(args.points)
        pose_model = load_pose_model(args.pose_model) if args.pose_model else None
        base, ext = os.path.splitext(args.video)
        out_video_path = args.output or f"{base}_y{ext or '.mp4'}"
        process_video(args.video, groups, out_video_path, pose_model)
        return

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {args.image}")

    base, ext = os.path.splitext(args.image)
    out_image_path = args.output or f"{base}_y{ext or '.png'}"
    out_points_path = f"{base}_y_pontos.json"

    groups = load_groups(args.points) if args.points else []
    drag_hit = None
    last_mouse = (0, 0)

    def on_mouse(event, x, y, flags, userdata):
        nonlocal drag_hit, last_mouse
        last_mouse = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = find_point_near(groups, x, y)
            if hit is not None:
                drag_hit = hit
            else:
                slot = first_free_slot(groups)
                if slot is None:
                    groups.append([None] * len(POINT_NAMES))
                    slot = (len(groups) - 1, 0)
                gi, pi = slot
                groups[gi][pi] = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if drag_hit is not None:
                gi, pi = drag_hit
                groups[gi][pi] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            drag_hit = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = find_point_near(groups, x, y)
            if hit is not None:
                gi, pi = hit
                groups[gi][pi] = None
                if all(v is None for v in groups[gi]):
                    groups.pop(gi)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    print("Clique esquerdo: adiciona ponto (ordem A,B,C,D; B é a junção) ou arrasta um existente.")
    print("Clique direito perto de um ponto: apaga só aquele ponto.")
    print("Teclas: d=apagar conjunto sob o cursor  r=reiniciar  s=salvar e sair  q/ESC=sair sem salvar")

    while True:
        frame = draw_structure(img, groups, drag_hit)
        frame = draw_help_menu(frame)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("d"):
            hit = find_point_near(groups, last_mouse[0], last_mouse[1], radius=GROUP_DELETE_RADIUS)
            if hit is not None:
                gi, _ = hit
                groups.pop(gi)
                drag_hit = None
                print(f"POSTO {gi + 1} apagado.")
            else:
                print("Nenhum POSTO perto do cursor para apagar.")
        elif key == ord("r"):
            groups.clear()
            drag_hit = None
        elif key == ord("s"):
            incomplete = [gi for gi, g in enumerate(groups) if None in g]
            if incomplete or not groups:
                print(f"Finalize todos os conjuntos ({len(POINT_NAMES)} pontos cada) antes de salvar.")
                continue
            final = draw_structure(img, groups)
            cv2.imwrite(out_image_path, final)
            save_groups(out_points_path, groups)
            print(f"Imagem salva em {out_image_path}")
            print(f"Pontos salvos em {out_points_path}")
            break
        elif key in (ord("q"), 27):
            print("Saindo sem salvar.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
