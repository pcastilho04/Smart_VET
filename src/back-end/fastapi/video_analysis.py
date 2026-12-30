"""Regras de análise de vídeo clínico canino — Smart VET, Fase 4.

Este módulo contém somente a lógica determinística: recebe detecções e
keypoints já extraídos (ver video.py) e devolve métricas, eventos fora do
padrão e o relatório. Não carrega modelos, o que permite testá-lo isoladamente.

Os limiares são heurísticas de triagem, não valores clinicamente validados.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from html import escape
from typing import Any, Callable, Optional

import numpy as np

Box = tuple[float, float, float, float]

# =========================================================
# ESQUELETO AP-10K (17 keypoints de quadrúpedes)
# =========================================================
NOSE, NECK, TAIL = 2, 3, 4
LIMBS = {
    "anterior esquerdo": (5, 6, 7),
    "anterior direito": (8, 9, 10),
    "posterior esquerdo": (11, 12, 13),
    "posterior direito": (14, 15, 16),
}
SKELETON = [
    (0, 1), (0, 2), (1, 2), (2, 3), (3, 4),
    (3, 5), (5, 6), (6, 7), (3, 8), (8, 9), (9, 10),
    (4, 11), (11, 12), (12, 13), (4, 14), (14, 15), (15, 16),
]

PROCEDURES = {"fisioterapia": "Fisioterapia", "cirurgia": "Cirurgia"}
SEVERITY_ORDER = {"baixo": 1, "medio": 2, "alto": 3}
SEVERITY_LABEL = {"baixo": "Baixo", "medio": "Médio", "alto": "Alto"}

EVENT_LABELS = {
    "queda_ou_decubito": "Queda ou decúbito",
    "angulo_articular_atipico": "Ângulo articular atípico",
    "assimetria_de_marcha": "Assimetria de marcha",
    "movimento_brusco": "Movimento brusco",
    "imobilidade_prolongada": "Imobilidade prolongada",
    "movimento_do_paciente": "Movimento do paciente em cirurgia",
    "paciente_fora_de_quadro": "Paciente fora de quadro",
    "paciente_fora_da_area": "Paciente fora da área definida",
    "sem_profissional": "Paciente sem profissional visível",
    "objeto_em_area_critica": "Objeto em área crítica",
}


@dataclass(frozen=True)
class Thresholds:
    keypoint_confidence: float = 0.4
    joint_z: float = 3.5
    joint_min_deviation_deg: float = 25.0
    joint_min_samples: int = 20
    joint_min_seconds: float = 0.3
    joint_transition_margin: float = 0.8   # ignora o ato de sentar, levantar ou deitar
    gait_asymmetry_pct: float = 40.0
    gait_min_seconds: float = 3.0
    gait_min_rom_deg: float = 15.0
    sudden_speed: float = 3.5          # comprimentos corporais por segundo; trote normal fica abaixo
    still_speed: float = 0.15
    walking_speed: float = 0.3
    still_seconds: float = 8.0
    surgery_motion_speed: float = 0.5
    sudden_fall_seconds: float = 1.0
    lying_seconds: float = 0.8
    lost_seconds: float = 2.0
    unattended_seconds: float = 5.0
    object_seconds: float = 0.3
    area_seconds: float = 1.0
    min_patient_coverage: float = 0.3
    min_pose_coverage: float = 0.3


@dataclass
class Dog:
    box: Box
    confidence: float
    keypoints: Optional[np.ndarray] = None  # (17, 3): x, y, confiança


@dataclass
class Frame:
    t: float
    segment: int = 0                        # muda a cada corte de cena
    dogs: list[Dog] = field(default_factory=list)
    persons: list[Box] = field(default_factory=list)
    objects: list[tuple[str, float, Box]] = field(default_factory=list)
    camera_shift: tuple[float, float] = (0.0, 0.0)  # px desde o quadro anterior
    size: tuple[int, int] = (1, 1)          # largura, altura


@dataclass
class Event:
    type: str
    start: float
    end: float
    severity: str
    description: str
    source: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "label": EVENT_LABELS[self.type],
            "start_seconds": round(self.start, 2),
            "end_seconds": round(self.end, 2),
            "severity": self.severity,
            "description": self.description,
            "source": self.source,
            "metrics": self.metrics,
        }


# =========================================================
# GEOMETRIA
# =========================================================
def iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def center(box: Box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def contains(area: Box, point: np.ndarray) -> bool:
    return bool(area[0] <= point[0] <= area[2] and area[1] <= point[1] <= area[3])


def expand(box: Box, ratio: float) -> Box:
    dx, dy = (box[2] - box[0]) * ratio, (box[3] - box[1]) * ratio
    return (box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy)


def body_length(box: Box) -> float:
    return max(box[2] - box[0], box[3] - box[1], 1.0)


def joint_angle(kpts: np.ndarray, joint: tuple[int, int, int], min_conf: float) -> float:
    """Ângulo em graus no ponto central; NaN se algum ponto não for confiável."""
    a, b, c = kpts[list(joint)]
    if min(a[2], b[2], c[2]) < min_conf:
        return float("nan")
    u, v = a[:2] - b[:2], c[:2] - b[:2]
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm < 1e-6:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1, 1))))


def classify_posture(kpts: Optional[np.ndarray], min_conf: float) -> str:
    """'em_pe', 'sentado', 'deitado' ou 'indefinida' (imagem 2D, câmera lateral)."""
    if kpts is None or min(kpts[NECK, 2], kpts[TAIL, 2]) < min_conf:
        return "indefinida"
    trunk = float(np.linalg.norm(kpts[NECK, :2] - kpts[TAIL, :2]))
    if trunk < 1:
        return "indefinida"

    def extension(names: tuple[str, str]) -> float:
        # Altura do ombro/quadril em relação à pata, em comprimentos de tronco.
        values = [
            (kpts[LIMBS[n][2], 1] - kpts[LIMBS[n][0], 1]) / trunk
            for n in names
            if min(kpts[LIMBS[n][0], 2], kpts[LIMBS[n][2], 2]) >= min_conf
        ]
        return max(values) if values else float("nan")

    front = extension(("anterior esquerdo", "anterior direito"))
    hind = extension(("posterior esquerdo", "posterior direito"))
    if np.isnan(front) or np.isnan(hind):
        return "indefinida"
    # Sentado: tronco inclinado, garupa junto ao chão. Testado antes porque, visto
    # de costas, as patas dianteiras ficam encobertas e parecem encolhidas.
    if hind < 0.35 and kpts[TAIL, 1] - kpts[NECK, 1] > 0.4 * trunk:
        return "sentado"
    if front < 0.3 and hind < 0.3:
        return "deitado"
    return "em_pe"


# =========================================================
# SELEÇÃO DO PACIENTE
# =========================================================
def select_patient(frames: list[Frame]) -> list[Optional[Dog]]:
    """Associa cães entre quadros e devolve, por cena, a trilha mais presente.

    Trilhas que não coincidem no tempo com a principal são tratadas como o mesmo
    paciente que voltou a ser detectado.
    """
    selected: list[Optional[Dog]] = [None] * len(frames)
    for segment in sorted({f.segment for f in frames}):
        tracks: list[dict[int, Dog]] = []
        for index, frame in enumerate(frames):
            if frame.segment != segment:
                continue
            free = list(tracks)
            for dog in sorted(frame.dogs, key=lambda d: -d.confidence):
                best, best_score = None, 0.0
                for track in free:
                    last_index = max(track)
                    if frame.t - frames[last_index].t > 2.0:
                        continue
                    last = track[last_index].box
                    distance = np.linalg.norm(center(last) - center(dog.box)) / body_length(last)
                    score = iou(last, dog.box) + max(0.0, 0.5 - distance)
                    if score > best_score:
                        best, best_score = track, score
                if best is None:
                    best = {}
                    tracks.append(best)
                else:
                    free = [t for t in free if t is not best]
                best[index] = dog
        tracks.sort(key=lambda t: -sum(body_length(d.box) / max(frames[i].size) for i, d in t.items()))
        for track in tracks:
            if all(selected[i] is None for i in range(min(track), max(track) + 1)):
                for index, dog in track.items():
                    selected[index] = dog
    return selected


# =========================================================
# EVENTOS
# =========================================================
def spans(
    frames: list[Frame], flags: list[bool], min_seconds: float, max_gap: float = 0.4,
) -> list[tuple[int, int]]:
    """Trechos em que flags é verdadeiro, tolerando falhas curtas, na mesma cena."""
    step = _frame_step(frames)
    result: list[tuple[int, int]] = []
    start = last = None
    for i, flag in enumerate(flags):
        if start is not None and (
            frames[i].segment != frames[last].segment
            or (flag and frames[i].t - frames[last].t > max_gap + step)
        ):
            result.append((start, last))
            start = last = None
        if flag:
            start = i if start is None else start
            last = i
    if start is not None:
        result.append((start, last))
    return [(a, b) for a, b in result if frames[b].t - frames[a].t + step >= min_seconds - 1e-6]


def _frame_step(frames: list[Frame]) -> float:
    return float(np.median(np.diff([f.t for f in frames]))) if len(frames) > 1 else 0.0


def patient_speed(frames: list[Frame], patient: list[Optional[Dog]]) -> np.ndarray:
    """Velocidade do paciente (comprimentos/s), descontado o movimento da câmera."""
    speed = np.full(len(frames), np.nan)
    window = max(1, round(0.4 / (_frame_step(frames) or 0.4)))  # dilui a oscilação das caixas
    camera = np.cumsum([f.camera_shift for f in frames], axis=0)
    for i in range(window, len(frames)):
        a, b = patient[i - window], patient[i]
        dt = frames[i].t - frames[i - window].t
        if a is None or b is None or dt <= 0 or frames[i].segment != frames[i - window].segment:
            continue
        shift = center(b.box) - center(a.box) - (camera[i] - camera[i - window])
        size_change = body_length(b.box) / body_length(a.box)
        if not 0.75 < size_change < 1.33:
            continue  # detecção parcial: a mudança da caixa não é deslocamento
        speed[i] = np.linalg.norm(shift) / body_length(b.box) / dt
    return _median3(speed)


def _median3(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    for i in range(len(values)):
        window = values[max(0, i - 1):i + 2]
        if not np.isnan(values[i]):
            out[i] = np.nanmedian(window)
    return out


def _rom(values: np.ndarray) -> float:
    return float(np.percentile(values, 90) - np.percentile(values, 10))


def analyze(
    frames: list[Frame],
    procedure: str = "fisioterapia",
    critical_area: Optional[Box] = None,
    limits: Thresholds = Thresholds(),
) -> dict[str, Any]:
    """Executa todas as regras. critical_area é relativa ao quadro (0 a 1)."""
    if procedure not in PROCEDURES:
        raise ValueError("Procedimento inválido.")
    if not frames:
        raise ValueError("O vídeo não contém quadros analisáveis.")

    surgery = procedure == "cirurgia"
    patient = select_patient(frames)
    present = [d is not None for d in patient]
    postures = [classify_posture(d.keypoints if d else None, limits.keypoint_confidence) for d in patient]
    speed = patient_speed(frames, patient)
    angles = {
        name: _median3(np.array([
            joint_angle(d.keypoints, joint, limits.keypoint_confidence)
            if d is not None and d.keypoints is not None else np.nan
            for d in patient
        ]))
        for name, joint in LIMBS.items()
    }
    pose_ok = [sum(not np.isnan(a[i]) for a in angles.values()) >= 2 for i in range(len(frames))]

    events: list[Event] = []

    def add(kind: str, flags: list[bool], seconds: float, severity: str, source: str,
            describe: Callable[[int, int], tuple[str, dict[str, Any]]], max_gap: float = 0.4) -> None:
        for a, b in spans(frames, flags, seconds, max_gap):
            description, metrics = describe(a, b)
            events.append(Event(kind, frames[a].t, frames[b].t, severity, description, source, metrics))

    # ---------------- Postura e marcha (ViTPose) ----------------
    if not surgery:
        events += _posture_events(frames, postures, limits)
        events += _joint_events(frames, postures, angles, limits)
        gait, gait_metrics = _gait_events(frames, postures, speed, angles, limits)
        events += gait
    else:
        gait_metrics = {}

    # ---------------- Movimento (YOLOv8 + fluxo óptico) ----------------
    def peak(a: int, b: int) -> float:
        return round(float(np.nanmax(speed[a:b + 1])), 2)

    fast = np.nan_to_num(speed, nan=0.0)
    if surgery:
        add("movimento_do_paciente", list(fast > limits.surgery_motion_speed), 0.3, "alto", "YOLOv8",
            lambda a, b: ("O paciente se moveu durante o procedimento, quando se espera imobilidade.",
                          {"peak_body_lengths_per_second": peak(a, b)}))
    else:
        add("movimento_brusco", list(fast > limits.sudden_speed), 0.2, "medio", "YOLOv8",
            lambda a, b: (f"Deslocamento súbito, com pico de {peak(a, b)} comprimentos corporais por segundo.",
                          {"peak_body_lengths_per_second": peak(a, b)}))
        still = [bool(p and s < limits.still_speed) for p, s in zip(present, np.nan_to_num(speed, nan=9.0))]
        add("imobilidade_prolongada", still, limits.still_seconds, "baixo", "YOLOv8",
            lambda a, b: (f"O paciente ficou praticamente imóvel por {frames[b].t - frames[a].t:.1f} s.",
                          {"seconds": round(frames[b].t - frames[a].t, 1)}))

    # ---------------- Presença, área crítica e objetos (YOLOv8) ----------------
    add("paciente_fora_de_quadro", [not p for p in present], limits.lost_seconds,
        "medio" if surgery else "baixo", "YOLOv8",
        lambda a, b: (f"O paciente não foi detectado por {frames[b].t - frames[a].t:.1f} s. "
                      "Pode ter saído de quadro, estar encoberto ou não ter sido reconhecido.", {}), 0.0)
    add("sem_profissional", [p and not f.persons for p, f in zip(present, frames)],
        limits.unattended_seconds, "alto" if surgery else "medio", "YOLOv8",
        lambda a, b: (f"Nenhuma pessoa visível junto ao paciente por {frames[b].t - frames[a].t:.1f} s.", {}), 0.5)

    areas: list[Optional[Box]] = []
    for frame, dog in zip(frames, patient):
        if critical_area:
            w, h = frame.size
            areas.append((critical_area[0] * w, critical_area[1] * h, critical_area[2] * w, critical_area[3] * h))
        else:
            areas.append(expand(dog.box, 0.1) if dog else None)
    if critical_area and not surgery:
        add("paciente_fora_da_area", [bool(d and not contains(a, center(d.box))) for d, a in zip(patient, areas)],
            limits.area_seconds, "medio", "YOLOv8",
            lambda a, b: ("O paciente saiu da área definida para o exercício.", {}))
    for label in sorted({o[0] for f in frames for o in f.objects}):
        add("objeto_em_area_critica",
            [bool(a and any(o[0] == label and contains(a, center(o[2])) for o in f.objects))
             for f, a in zip(frames, areas)],
            limits.object_seconds, "medio", "YOLOv8",
            lambda a, b, label=label: (
                f"Possível {label} na área crítica. Confirmar na imagem: o detector pode confundir objetos.",
                {"object": label}),
            max_gap=1.5)  # une detecções intermitentes do mesmo objeto

    events.sort(key=lambda e: (e.start, -SEVERITY_ORDER[e.severity]))

    # ---------------- Conclusão ----------------
    patient_coverage = sum(present) / len(frames)
    pose_coverage = sum(pose_ok) / len(frames)
    conclusive = patient_coverage >= limits.min_patient_coverage and (
        surgery or pose_coverage >= limits.min_pose_coverage)
    top = max((SEVERITY_ORDER[e.severity] for e in events), default=0)
    risk = {0: "baixo", 1: "baixo", 2: "medio", 3: "alto"}[top]
    known = [p for p in postures if p != "indefinida"]
    return {
        "status": ("inconclusivo" if not conclusive else "com_desvios" if events else "sem_desvios"),
        "risk_level": risk if conclusive or top > 1 else "indeterminado",
        "events": [e.to_dict() for e in events],
        "metrics": {
            "patient_coverage_pct": round(100 * patient_coverage, 1),
            "pose_coverage_pct": round(100 * pose_coverage, 1),
            "scene_cuts": max(0, sum(n >= 5 for n in Counter(f.segment for f in frames).values()) - 1),
            "posture_pct": {p: round(100 * known.count(p) / len(known), 1) for p in sorted(set(known))},
            "median_speed_body_lengths_per_second": (
                round(float(np.nanmedian(speed)), 2) if not np.all(np.isnan(speed)) else None),
            "joint_angles_deg": {
                name: {"median": round(float(np.nanmedian(a)), 1),
                       "range_of_motion": round(_rom(a[~np.isnan(a)]), 1),
                       "samples": int((~np.isnan(a)).sum())}
                for name, a in angles.items() if (~np.isnan(a)).sum() >= 5},
            "gait_symmetry": gait_metrics,
        },
        "_patient": patient,
        "_areas": areas if critical_area else None,
        "_postures": postures,
    }


def _posture_events(frames: list[Frame], postures: list[str], limits: Thresholds) -> list[Event]:
    events = []
    for a, b in spans(frames, [p == "deitado" for p in postures], limits.lying_seconds):
        previous = next((i for i in range(a - 1, -1, -1)
                         if frames[i].segment == frames[a].segment and postures[i] == "em_pe"), None)
        if previous is None:
            continue  # o vídeo já começa com o paciente deitado: não há transição
        seconds = frames[a].t - frames[previous].t
        sudden = seconds <= limits.sudden_fall_seconds
        events.append(Event(
            "queda_ou_decubito", frames[a].t, frames[b].t, "alto" if sudden else "medio",
            ("Passagem súbita de em pé para deitado; verificar possível queda."
             if sudden else "O paciente deitou durante o exercício; verificar fadiga ou dor."),
            "ViTPose", {"transition_seconds": round(seconds, 2)}))
    return events


def _joint_events(frames, postures, angles, limits) -> list[Event]:
    """Compara cada articulação com o padrão do próprio paciente na mesma cena."""
    events = []
    times = np.array([f.t for f in frames])
    changing = np.array([f.t for f, p in zip(frames, postures) if p in ("sentado", "deitado")])
    standing = np.array([
        p == "em_pe" and not np.any(np.abs(changing - t) <= limits.joint_transition_margin)
        for p, t in zip(postures, times)])
    segments = np.array([f.segment for f in frames])
    for name, series in angles.items():
        for segment in np.unique(segments):
            valid = standing & (segments == segment) & ~np.isnan(series)
            if valid.sum() < limits.joint_min_samples:
                continue
            median = float(np.median(series[valid]))
            mad = max(float(np.median(np.abs(series[valid] - median))), 3.0)
            deviation = np.where(valid, np.abs(series - median), 0.0)
            flags = (0.6745 * deviation / mad > limits.joint_z) & (deviation > limits.joint_min_deviation_deg)
            for a, b in spans(frames, list(flags), limits.joint_min_seconds, 0.2):
                worst = a + int(np.argmax(deviation[a:b + 1]))
                joint = "cotovelo" if name.startswith("anterior") else "joelho"
                events.append(Event(
                    "angulo_articular_atipico", frames[a].t, frames[b].t, "medio",
                    f"{joint.capitalize()} do membro {name} em {series[worst]:.0f}°, "
                    f"contra mediana de {median:.0f}° do próprio paciente.",
                    "ViTPose", {"limb": name, "angle_deg": round(float(series[worst]), 1),
                                "baseline_deg": round(median, 1)}))
    return events


def _gait_events(frames, postures, speed, angles, limits) -> tuple[list[Event], dict[str, Any]]:
    """Compara a amplitude de movimento esquerda × direita durante a marcha."""
    events: list[Event] = []
    metrics: dict[str, Any] = {}
    step = _frame_step(frames)
    walking = np.array([p == "em_pe" for p in postures]) & (np.nan_to_num(speed, nan=0.0) > limits.walking_speed)
    for pair, joint in (("anterior", "cotovelo"), ("posterior", "joelho")):
        left, right = angles[f"{pair} esquerdo"], angles[f"{pair} direito"]
        valid = walking & ~np.isnan(left) & ~np.isnan(right)
        if valid.sum() * step < limits.gait_min_seconds:
            continue
        rom_left, rom_right = _rom(left[valid]), _rom(right[valid])
        mean = (rom_left + rom_right) / 2
        if mean < limits.gait_min_rom_deg:
            continue
        index = 100 * abs(rom_left - rom_right) / mean
        metrics[pair] = {"left_rom_deg": round(rom_left, 1), "right_rom_deg": round(rom_right, 1),
                         "asymmetry_pct": round(index, 1)}
        if index > limits.gait_asymmetry_pct:
            weak = "esquerdo" if rom_left < rom_right else "direito"
            where = np.flatnonzero(valid)
            events.append(Event(
                "assimetria_de_marcha", frames[where[0]].t, frames[where[-1]].t, "medio",
                f"Menor amplitude do {joint} no membro {pair} {weak} ({rom_left:.0f}° à esquerda, "
                f"{rom_right:.0f}° à direita). Pode indicar claudicação ou efeito do ângulo da câmera.",
                "ViTPose", metrics[pair]))
    return events, metrics


# =========================================================
# RELATÓRIO
# =========================================================
LIMITATIONS = [
    "Triagem automatizada: não estabelece diagnóstico e exige revisão do médico-veterinário.",
    "Os limiares são heurísticos e não foram validados clinicamente.",
    "Os ângulos são 2D: câmera oblíqua ou membro encoberto alteram os valores.",
    "O YOLOv8 usa classes COCO: procura tesoura, faca, celular, garrafa e copo, não reconhece instrumentos "
    "cirúrgicos e pode confundi-los com esses objetos.",
    "A ausência de eventos não significa ausência de alterações clínicas.",
]


def build_interpretation(result: dict[str, Any], procedure: str) -> dict[str, Any]:
    """Resumo no mesmo formato usado pelos módulos tabular e de imagem."""
    events, metrics = result["events"], result["metrics"]
    name = PROCEDURES[procedure].lower()
    if result["status"] == "inconclusivo":
        summary = (f"Análise inconclusiva: paciente visível em {metrics['patient_coverage_pct']}% e pose "
                   f"confiável em {metrics['pose_coverage_pct']}% dos quadros.")
    elif events:
        summary = f"{len(events)} evento(s) fora do padrão esperado no vídeo de {name}."
    else:
        summary = f"Nenhum evento fora do padrão foi detectado no vídeo de {name}."
    kinds = {e["type"] for e in events}
    actions = []
    if result["status"] == "inconclusivo":
        actions.append("Regravar com o cão inteiro em quadro, câmera fixa e visão lateral.")
    if kinds & {"queda_ou_decubito", "movimento_do_paciente"}:
        actions.append("Avaliar o paciente presencialmente, com prioridade para os trechos de risco alto.")
    if kinds & {"assimetria_de_marcha", "angulo_articular_atipico"}:
        actions.append("Confirmar os achados de marcha com exame ortopédico e vídeo dos dois lados.")
    if kinds & {"objeto_em_area_critica", "sem_profissional", "paciente_fora_da_area"}:
        actions.append("Revisar o cumprimento do protocolo nos horários indicados.")
    if events:
        actions.append("Rever no vídeo os trechos listados antes de qualquer conduta.")
    return {
        "summary": summary,
        "risk_level": result["risk_level"],
        "explanation": "Pose canina por ViTPose (AP-10K), detecção por YOLOv8 e regras determinísticas.",
        "actionable_insights": actions,
        "limitations": LIMITATIONS,
        "model_used": "yolov8s + vitpose-s-ap10k",
        "provider": "rules",
        "generated_by": "rules",
    }


def build_html_report(report: dict[str, Any], images: dict[int, str]) -> str:
    """Relatório autônomo. images: índice do evento -> JPEG em base64."""
    e = lambda value: escape(str(value))  # noqa: E731
    m = report["metrics"]
    blocks = []
    for index, event in enumerate(report["events"]):
        picture = (f'<img alt="Quadro do evento" src="data:image/jpeg;base64,{images[index]}">'
                   if index in images else "")
        blocks.append(
            f'<section class="event {e(event["severity"])}"><h3>{e(event["label"])} — risco '
            f'{e(SEVERITY_LABEL[event["severity"]]).lower()}</h3><p><b>{event["start_seconds"]:.1f} s a '
            f'{event["end_seconds"]:.1f} s</b> · origem: {e(event["source"])}</p>'
            f'<p>{e(event["description"])}</p>{picture}</section>')
    angle_rows = "".join(
        f"<tr><td>{e(name)}</td><td>{v['median']}°</td><td>{v['range_of_motion']}°</td></tr>"
        for name, v in m["joint_angles_deg"].items())
    bullets = lambda items: "".join(f"<li>{e(i)}</li>" for i in items)  # noqa: E731
    info = report["interpretation"]
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Smart VET — Relatório de vídeo</title><style>
body{{font:16px/1.5 Arial,sans-serif;color:#222;max-width:860px;margin:32px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left}}
.event{{border:1px solid #ccc;border-radius:6px;padding:4px 16px 16px;margin:16px 0;break-inside:avoid}}
.event.alto h3{{color:#a61b1b}}.event.medio h3{{color:#8a5a00}}img{{max-width:100%}}
</style></head><body>
<h1>Relatório de análise de vídeo</h1>
<p>{e(PROCEDURES[report["procedure"]])} · arquivo {e(report["filename"])} · {report["video"]["analyzed_seconds"]} s
analisados · gerado em {e(report["created_at"])}</p>
<h2>Resumo</h2><p>{e(info["summary"])}</p><p><b>Nível de risco:</b> {e(report["risk_level"])}</p>
<ul>{bullets(info["actionable_insights"])}</ul>
<h2>Desvios encontrados</h2>{"".join(blocks) or "<p>Nenhum evento registrado.</p>"}
<h2>Medidas</h2><table>
<tr><th>Paciente visível</th><td>{m["patient_coverage_pct"]}% dos quadros</td></tr>
<tr><th>Pose confiável</th><td>{m["pose_coverage_pct"]}% dos quadros</td></tr>
<tr><th>Cortes de cena</th><td>{m["scene_cuts"]}</td></tr></table>
{f"<h3>Ângulos articulares</h3><table><tr><th>Membro</th><th>Mediana</th><th>Amplitude</th></tr>{angle_rows}</table>" if angle_rows else ""}
<h2>Limitações</h2><ul>{bullets(info["limitations"])}</ul></body></html>"""
