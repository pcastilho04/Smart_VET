"""Aba de análise de vídeo clínico canino — Smart VET, Fase 4."""
import requests
import streamlit as st

PROCEDURES = {"Fisioterapia": "fisioterapia", "Cirurgia": "cirurgia"}
RISK = {"baixo": "Baixo", "medio": "Médio", "alto": "Alto", "indeterminado": "Indeterminado"}
STATE = "video_analysis_result"
TIMEOUT_SECONDS = 1200


def _error_message(response):
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return detail if isinstance(detail, str) else f"A API respondeu com erro {response.status_code}."


def _download(url, headers):
    response = requests.get(url, headers=headers, timeout=120)
    response.raise_for_status()
    return response.content


def _render_result(state):
    result = state["result"]
    metrics = result["metrics"]

    if result["alert"]:
        st.error("Alerta de risco alto: reveja os trechos indicados com prioridade.")
    elif result["status"] == "inconclusivo":
        st.warning("Análise inconclusiva: o vídeo não permitiu avaliar o paciente com segurança.")
    elif result["events"]:
        st.warning("Foram encontrados desvios em relação ao padrão esperado.")
    else:
        st.success("Nenhum evento fora do padrão foi detectado.")

    if result["video"]["truncated"]:
        st.info(f"Só os primeiros {result['video']['analyzed_seconds']:.0f} s do vídeo foram analisados.")

    columns = st.columns(4)
    columns[0].metric("Nível de risco", RISK.get(result["risk_level"], result["risk_level"]))
    columns[1].metric("Eventos", len(result["events"]))
    columns[2].metric("Paciente visível", f"{metrics['patient_coverage_pct']:.0f}%")
    columns[3].metric("Pose confiável", f"{metrics['pose_coverage_pct']:.0f}%")

    if state.get("video"):
        st.video(state["video"], format="video/webm")

    if result["events"]:
        st.subheader("Desvios encontrados")
        st.dataframe(
            [
                {
                    "Início (s)": event["start_seconds"],
                    "Fim (s)": event["end_seconds"],
                    "Risco": RISK[event["severity"]],
                    "Evento": event["label"],
                    "Descrição": event["description"],
                }
                for event in result["events"]
            ],
            hide_index=True,
            width="stretch",
        )

    if state.get("report"):
        st.download_button(
            "Baixar relatório",
            state["report"],
            file_name=f"relatorio_video_{result['analysis_id'][:8]}.html",
            mime="text/html",
        )

    record = result.get("patient_record_update")
    if record and record.get("status") == "recorded":
        st.caption("Resultado anexado ao prontuário do paciente selecionado.")
    elif record:
        st.warning(record.get("message", "Não foi possível anexar o resultado ao prontuário."))

    interpretation = result["interpretation"]
    if interpretation["actionable_insights"]:
        st.subheader("Próximos passos")
        for item in interpretation["actionable_insights"]:
            st.write(f"- {item}")
    with st.expander("Limitações da análise"):
        for item in interpretation["limitations"]:
            st.write(f"- {item}")
    with st.expander("Resposta completa da API"):
        st.json(result)


def render_video(FASTAPI_URL, api_headers):
    st.subheader("🎥 Análise de vídeo clínico")
    st.write(
        "Envie a gravação de uma sessão de fisioterapia ou cirurgia de um cão. "
        "Para avaliar a marcha, use câmera fixa, visão lateral e o cão inteiro em quadro."
    )

    uploaded_file = st.file_uploader(
        "Vídeo do paciente",
        type=["mp4", "mov", "avi", "mkv", "webm", "ogv", "m4v"],
        key="video_upload",
        max_upload_size=100,  # MB; igual a MAX_VIDEO_BYTES no backend
    )
    procedure = st.radio("Procedimento", list(PROCEDURES), horizontal=True, key="video_procedure")
    critical_area = ""
    if st.checkbox("Definir a área crítica manualmente", key="video_use_area"):
        horizontal = st.slider("Largura da área (% do quadro)", 0, 100, (20, 80), key="video_area_x")
        vertical = st.slider("Altura da área (% do quadro)", 0, 100, (20, 90), key="video_area_y")
        critical_area = f"{horizontal[0]},{vertical[0]},{horizontal[1]},{vertical[1]}"
    else:
        st.caption("A área crítica será o entorno do paciente.")

    if st.button("Analisar vídeo", type="primary", key="video_submit"):
        st.session_state.pop(STATE, None)
        if not uploaded_file:
            st.warning("Envie um vídeo primeiro.")
            return
        try:
            with st.spinner("Analisando o vídeo. Isso pode levar alguns minutos..."):
                response = requests.post(
                    f"{FASTAPI_URL}/predict/video",
                    files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type or "video/mp4")},
                    data={"procedure": PROCEDURES[procedure], "critical_area": critical_area},
                    headers=api_headers(),
                    timeout=TIMEOUT_SECONDS,
                )
                if not response.ok:
                    st.error(_error_message(response))
                    return
                state = {"result": response.json()}
                base = f"{FASTAPI_URL}/predict/video/{state['result']['analysis_id']}"
                try:
                    state["video"] = _download(f"{base}/annotated", api_headers())
                    state["report"] = _download(f"{base}/report", api_headers())
                except requests.exceptions.RequestException:
                    st.warning("A análise terminou, mas o vídeo anotado ou o relatório não pôde ser baixado.")
                st.session_state[STATE] = state
        except requests.exceptions.Timeout:
            st.error("A análise do vídeo excedeu o tempo limite. Tente um trecho menor.")
            return
        except (requests.exceptions.RequestException, ValueError):
            st.error("Não foi possível conectar à API de análise de vídeo.")
            return

    # Mantido na sessão para sobreviver aos reruns, como o do botão de download.
    if STATE in st.session_state:
        _render_result(st.session_state[STATE])
