"""Testes das regras de análise de vídeo. Não exigem API, modelos nem .env.

Executar: python -m pytest test_video_analysis.py   (requer numpy)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "back-end" / "fastapi"))

import video_analysis as va  # noqa: E402

FPS = 10


def dog(x=300.0, posture="em_pe", knee_left=0.0, knee_right=0.0, confidence=1.0):
    """Cão sintético de perfil; tronco de 200 px e joelhos deslocáveis em px."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = confidence
    leg = {"em_pe": 150, "sentado": 150, "deitado": 20}[posture]
    y = 200
    tail_y = y + 130 if posture == "sentado" else y
    hind = 20 if posture == "sentado" else leg
    k[va.NOSE, :2], k[va.NECK, :2], k[va.TAIL, :2] = (x + 150, y - 40), (x + 100, y), (x - 100, tail_y)
    for name, (a, b, c) in va.LIMBS.items():
        front = name.startswith("anterior")
        base_x, base_y, length = (x + 90, y, leg) if front else (x - 90, tail_y, hind)
        bend = 0 if front else (knee_left if name.endswith("esquerdo") else knee_right)
        k[a, :2], k[b, :2], k[c, :2] = (
            (base_x, base_y), (base_x + bend, base_y + length / 2), (base_x, base_y + length))
    return va.Dog((x - 130, 140, x + 170, 380), 0.9, k)


def video(seconds, make, persons=True, objects=()):
    frames = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        d = make(t)
        frames.append(va.Frame(t, 0, [d] if d else [], [(500, 50, 600, 400)] if persons else [],
                               list(objects), (0.0, 0.0), (1000, 500)))
    return frames


def kinds(result):
    return [e["type"] for e in result["events"]]


@pytest.mark.parametrize("posture", ["em_pe", "sentado", "deitado"])
def test_posture(posture):
    assert va.classify_posture(dog(posture=posture).keypoints, 0.4) == posture


def test_low_confidence_pose_is_undefined():
    assert va.classify_posture(dog(confidence=0.1).keypoints, 0.4) == "indefinida"


def test_regular_session_has_no_events():
    result = va.analyze(video(6, lambda t: dog(300 + 100 * t)))
    assert result["status"] == "sem_desvios"
    assert result["risk_level"] == "baixo"


def test_sudden_fall_is_high_risk():
    result = va.analyze(video(6, lambda t: dog(posture="em_pe" if t < 3 else "deitado")))
    assert kinds(result) == ["queda_ou_decubito"]
    assert result["risk_level"] == "alto"
    assert result["events"][0]["start_seconds"] == pytest.approx(3.0)


def test_video_starting_with_dog_lying_is_not_a_fall():
    assert "queda_ou_decubito" not in kinds(va.analyze(video(4, lambda t: dog(posture="deitado"))))


def test_fall_is_not_reported_across_scene_cut():
    frames = video(6, lambda t: dog(posture="em_pe" if t < 3 else "deitado"))
    for f in frames:
        f.segment = int(f.t >= 3)
    assert "queda_ou_decubito" not in kinds(va.analyze(frames))


def gait(left, right):
    return lambda t: dog(200 + 100 * t, knee_left=left * np.sin(6 * t), knee_right=right * np.sin(6 * t + 3))


def test_gait_asymmetry_names_the_weaker_side():
    events = va.analyze(video(7, gait(45, 12)))["events"]
    event = next(e for e in events if e["type"] == "assimetria_de_marcha")
    assert "posterior direito" in event["description"]


def test_symmetric_gait_is_not_flagged():
    result = va.analyze(video(7, gait(40, 40)))
    assert "assimetria_de_marcha" not in kinds(result)
    assert result["metrics"]["gait_symmetry"]["posterior"]["asymmetry_pct"] < 15


def test_atypical_joint_angle():
    result = va.analyze(video(6, lambda t: dog(knee_left=70 if 3 <= t < 3.6 else 0)))
    assert "angulo_articular_atipico" in kinds(result)


def test_sudden_movement():
    result = va.analyze(video(6, lambda t: dog(300 if t < 3 else 300 + min(t - 3, 0.6) * 1500)))
    assert "movimento_brusco" in kinds(result)


def test_camera_motion_is_not_patient_motion():
    frames = video(6, lambda t: dog(200 + 900 * t))
    for f in frames[1:]:
        f.camera_shift = (90.0, 0.0)
    assert "movimento_brusco" not in kinds(va.analyze(frames))


def test_surgery_rules():
    phone = ("celular", 0.9, (280.0, 200.0, 300.0, 230.0))
    result = va.analyze(video(6, lambda t: dog(300 + 300 * max(0, t - 4), "deitado"), persons=False,
                              objects=[phone]), "cirurgia")
    assert {"movimento_do_paciente", "sem_profissional", "objeto_em_area_critica"} <= set(kinds(result))
    assert result["risk_level"] == "alto"


def test_object_outside_critical_area_is_ignored():
    phone = ("celular", 0.9, (900.0, 10.0, 920.0, 30.0))
    assert "objeto_em_area_critica" not in kinds(
        va.analyze(video(3, lambda t: dog(posture="deitado"), objects=[phone]), "cirurgia"))


def test_missing_patient_is_inconclusive_not_normal():
    result = va.analyze(video(5, lambda t: None))
    assert result["status"] == "inconclusivo"
    assert result["risk_level"] == "indeterminado"
    assert "paciente_fora_de_quadro" in kinds(result)


def test_html_report_escapes_filename():
    result = va.analyze(video(6, lambda t: dog(posture="em_pe" if t < 3 else "deitado")))
    report = {k: v for k, v in result.items() if not k.startswith("_")}
    report |= {"filename": "<script>x</script>.mp4", "procedure": "fisioterapia", "created_at": "2026-01-01",
               "video": {"analyzed_seconds": 6}, "interpretation": va.build_interpretation(result, "fisioterapia")}
    html = va.build_html_report(report, {0: "QUJD"})
    assert "<script>" not in html and "Queda ou decúbito" in html and "base64,QUJD" in html
